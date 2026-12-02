//! Exact weight-only quantized mat-vec products and direct dequantization on the CUDA backend.
//!
//! The kernels live in `kernels/w8a16_impl.h` and are compiled with NVRTC for the GPU's compute capability
//! the first time a (weight type, activation dtype, rows) combination is used, one small module
//! per kernel. They back [`super::QTensor::forward_exact`] and [`super::QTensor::dequantize_to`]:
//!
//! * `matvec`: `y = x · dequant(W)ᵀ` for at most [`MV_MAX_ROWS`] input rows. The weights are
//!   dequantized in f32 inside the kernel (bit exact with the CPU `to_float`), the f32 / f16 /
//!   bf16 activations are read directly and widened exactly, products are accumulated in f32 and
//!   the output is written in the activation dtype (one rounding). No activation quantization.
//! * `dequantize`: Q8_0 / Q4_0 / Q4K / Q5K / Q6K blocks or F32 / F16 / BF16 elements straight to
//!   an f32 / f16 / bf16 buffer, one rounding and no f32 intermediate.
//! * `gemm_tiles`: the prefill path, `x · Wᵀ` with `W` dequantized in row tiles into a transient
//!   buffer and multiplied by cuBLAS (f32 accumulation and f32 split-k reductions, f16 / bf16
//!   results rounded once).

use super::GgmlDType;
use crate::cuda_backend::{CudaDevice, CudaStorage, CudaStorageSlice, WrapErr};
use crate::{bail, DType, Result};
use cudarc::driver::{CudaFunction, CudaSlice, CudaView, LaunchConfig, PushKernelArg};

const SOURCE: &str = include_str!("../../kernels/w8a16_impl.h");

/// Largest number of input rows (product of the leading dims) handled by [`matvec`].
pub const MV_MAX_ROWS: usize = 8;

/// Largest number of input rows handled by the Tier-2 on-chip fused tile GEMM [`tile16`]
/// (`8 < rows <= 16`, single pass over weights; `M > 16` dispatches to cuBLAS Tensor Cores).
pub const TILE16_MAX_ROWS: usize = 16;

/// Launch shape of the mat-vec kernel: `warps_per_row` warps split the k range of one weight
/// row, a thread block covers `rows_per_block` weight rows, every lane unrolls its task loop
/// `unroll` times.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MvConfig {
    pub warps_per_row: usize,
    pub rows_per_block: usize,
    pub unroll: usize,
}

/// `CANDLE_W8A16_MV=<warps_per_row>x<rows_per_block>[x<unroll>]` overrides the tuned launch
/// shape (benchmarking aid; invalid values are ignored).
fn env_mv_config() -> Option<MvConfig> {
    static CFG: std::sync::OnceLock<Option<MvConfig>> = std::sync::OnceLock::new();
    *CFG.get_or_init(|| {
        let s = std::env::var("CANDLE_W8A16_MV").ok()?;
        let v: Vec<usize> = s
            .split('x')
            .map(|p| p.trim().parse::<usize>().ok())
            .collect::<Option<_>>()?;
        let (w, r, u) = match v[..] {
            [w, r] => (w, r, 2),
            [w, r, u] => (w, r, u),
            _ => return None,
        };
        let pow2 = |v: usize| matches!(v, 1 | 2 | 4 | 8);
        let ok = pow2(w) && pow2(r) && pow2(u) && w * r <= 16;
        ok.then_some(MvConfig {
            warps_per_row: w,
            rows_per_block: r,
            unroll: u,
        })
    })
}

/// Tuned launch shape (RTX 3050 Laptop / sm_86, `w8a16_bench_cuda` in
/// `tests/quantized_tests.rs`). One decode row of the Qwen3-0.6B tied lm_head (151936 x 1024
/// Q8_0, 165 MB) takes ~893 us, i.e. ~185 GB/s, the memory bandwidth of the part; the layer
/// shapes (1-3 MB) are bound by the per-launch cost. Shapes from 1x4 to 2x4 (warps per row x
/// rows per block) and unroll 1-4 measure within noise; 4 or more warps per row lose up to 2x
/// on rows of at most 3072 weights, so long rows only get more warps from 4 x 128 lane tasks.
pub fn mv_config(wtype: GgmlDType, k: usize, _n: usize) -> MvConfig {
    if let Some(c) = env_mv_config() {
        return c;
    }
    let tasks_per_row = match decoder(wtype) {
        Some(d) => k / d.qk * d.tasks,
        None => k / 8,
    };
    // Keep at least ~4 lane tasks per lane in flight; split long rows over several warps.
    let warps_per_row = if tasks_per_row >= 32 * 4 * 4 {
        4
    } else if tasks_per_row >= 32 * 4 * 2 {
        2
    } else {
        1
    };
    MvConfig {
        warps_per_row,
        rows_per_block: 4 / warps_per_row.min(4),
        unroll: 2,
    }
}

#[derive(Clone, Copy)]
struct Decoder {
    sfx: &'static str,
    ty: &'static str,
    qk: usize,
    tasks: usize,
}

fn decoder(dtype: GgmlDType) -> Option<Decoder> {
    let (sfx, ty, qk, tasks) = match dtype {
        GgmlDType::Q8_0 => ("q8_0", "DecQ8_0", 32, 4),
        GgmlDType::Q4_0 => ("q4_0", "DecQ4_0", 32, 2),
        GgmlDType::Q4K => ("q4k", "DecQ4K", 256, 16),
        GgmlDType::Q5K => ("q5k", "DecQ5K", 256, 16),
        GgmlDType::Q6K => ("q6k", "DecQ6K", 256, 8),
        _ => return None,
    };
    Some(Decoder { sfx, ty, qk, tasks })
}

/// Weight types with an exact mat-vec kernel.
pub fn mv_supported(dtype: GgmlDType) -> bool {
    decoder(dtype).is_some()
}

/// Weight types [`dequantize`] converts directly (block types with a decoder and the float
/// element types).
pub fn dq_supported(dtype: GgmlDType) -> bool {
    decoder(dtype).is_some() || matches!(dtype, GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16)
}

fn elem_ctype(dtype: DType) -> Result<(&'static str, &'static str)> {
    match dtype {
        DType::F32 => Ok(("f32", "float")),
        DType::F16 => Ok(("f16", "w_f16")),
        DType::BF16 => Ok(("bf16", "w_bf16")),
        d => bail!("w8a16: unsupported dtype {d:?} (expected f32, f16 or bf16)"),
    }
}

fn ggml_float_ctype(dtype: GgmlDType) -> Option<(&'static str, &'static str, DType)> {
    match dtype {
        GgmlDType::F32 => Some(("f32", "float", DType::F32)),
        GgmlDType::F16 => Some(("f16", "w_f16", DType::F16)),
        GgmlDType::BF16 => Some(("bf16", "w_bf16", DType::BF16)),
        _ => None,
    }
}

fn dtype_code(dtype: DType) -> Result<u8> {
    match dtype {
        DType::F32 => Ok(1),
        DType::F16 => Ok(2),
        DType::BF16 => Ok(3),
        d => bail!("w8a16: unsupported dtype {d:?} (expected f32, f16 or bf16)"),
    }
}

fn ggml_code(dtype: GgmlDType) -> u8 {
    dtype as u8
}

#[inline]
fn pack_key(tag: u8, a: u8, b: u8, c: u8, d: u8, e: u8, f: u8) -> u64 {
    (tag as u64)
        | ((a as u64) << 8)
        | ((b as u64) << 16)
        | ((c as u64) << 24)
        | ((d as u64) << 32)
        | ((e as u64) << 40)
        | ((f as u64) << 48)
}

/// Cached kernel `name` of the module built from `kernels/w8a16_impl.h` + `inst` (compiled on
/// first use, backed by the per-device integer-keyed function handle cache and the process +
/// on-disk NVRTC PTX cache). Zero string allocations on cache hit.
fn cached_func(
    dev: &CudaDevice,
    key: u64,
    build: impl FnOnce() -> Result<(String, String)>,
) -> Result<CudaFunction> {
    dev.get_or_compile_w8a16_func(key, || {
        let (name, inst) = build()?;
        let module = format!("candle_{name}");
        let src = format!("{}\n{inst}\n", crate::accel::sources::strip_includes(SOURCE));
        Ok((name, module, src))
    })
}

fn grid_1d(work: usize, threads: usize) -> u32 {
    work.div_ceil(threads).clamp(1, 1 << 16) as u32
}

/// `y[m, :] = dequant(W) · x[m, :]` for the `rows` contiguous input rows of `x` starting at
/// element `x_off`. `w` holds an `n × k` matrix of `wtype` blocks; the output is a fresh
/// `rows × n` buffer of the dtype of `x`. Requires `rows <= MV_MAX_ROWS`, `k % block == 0`
/// and an `x_off` whose byte offset is a multiple of 16 (the kernel loads 16 byte vectors).
#[allow(clippy::too_many_arguments)]
pub fn matvec(
    dev: &CudaDevice,
    w: &CudaSlice<u8>,
    wtype: GgmlDType,
    n: usize,
    k: usize,
    x: &CudaStorage,
    x_off: usize,
    rows: usize,
) -> Result<CudaStorage> {
    use crate::backend::BackendStorage;
    let Some(d) = decoder(wtype) else {
        bail!("w8a16 matvec: unsupported weight type {wtype:?}")
    };
    if rows == 0 || rows > MV_MAX_ROWS {
        bail!("w8a16 matvec: {rows} rows (expected 1..={MV_MAX_ROWS})")
    }
    if k == 0 || !k.is_multiple_of(d.qk) || n == 0 || n > i32::MAX as usize {
        bail!("w8a16 matvec: unsupported shape n={n} k={k} for {wtype:?}")
    }
    let x_dt_code = dtype_code(x.dtype())?;
    if (x_off * x.dtype().size_in_bytes()) % 16 != 0 {
        bail!("w8a16 matvec: input offset {x_off} is not 16 byte aligned")
    }
    let row_bytes = (k / d.qk * wtype.type_size()) as i64;
    let cfg = mv_config(wtype, k, n);
    let (wpr, rpb, unr) = (cfg.warps_per_row, cfg.rows_per_block, cfg.unroll);
    let key = pack_key(
        1,
        ggml_code(wtype),
        x_dt_code,
        rows as u8,
        wpr as u8,
        rpb as u8,
        unr as u8,
    );
    let f = cached_func(dev, key, || {
        let (xs, xc) = elem_ctype(x.dtype())?;
        let name = format!("w8a16_mv_{}_{xs}_m{rows}_w{wpr}_r{rpb}_u{unr}", d.sfx);
        let inst = format!(
            "W8A16_MV_KERNEL({name}, {}, {xc}, {rows}, {wpr}, {rpb}, {unr})",
            d.ty
        );
        Ok((name, inst))
    })?;
    let lc = LaunchConfig {
        grid_dim: (n.div_ceil(rpb) as u32, 1, 1),
        block_dim: (32, wpr as u32, rpb as u32),
        shared_mem_bytes: 0,
    };
    let (k_i, n_i) = (k as i32, n as i32);
    macro_rules! launch {
        ($s:expr, $t:ty) => {{
            let xv = $s.slice(x_off..x_off + rows * k);
            // SAFETY: the kernel writes every one of the rows * n outputs.
            let mut out = unsafe { dev.alloc::<$t>(rows * n)? };
            let stream = dev.cuda_stream();
            let mut b = stream.launch_builder(&f);
            b.arg(w)
                .arg(&xv)
                .arg(&mut out)
                .arg(&k_i)
                .arg(&n_i)
                .arg(&row_bytes);
            // SAFETY: the arguments match W8A16_MV_KERNEL.
            unsafe { b.launch(lc) }.w()?;
            Ok(CudaStorage::wrap_cuda_slice(out, dev.clone()))
        }};
    }
    match &x.slice {
        CudaStorageSlice::F32(s) => launch!(s, f32),
        CudaStorageSlice::F16(s) => launch!(s, half::f16),
        CudaStorageSlice::BF16(s) => launch!(s, half::bf16),
        _ => bail!("w8a16 matvec: unsupported input dtype {:?}", x.dtype()),
    }
}

/// Tier-2 on-chip fused tile GEMM (`8 < rows <= 16`, `BM = 16`, `BN = 4/block`) avoiding the
/// transient HBM dequantization staging buffer while keeping exact F32 accumulation.
#[allow(clippy::too_many_arguments)]
pub fn tile16(
    dev: &CudaDevice,
    w: &CudaSlice<u8>,
    wtype: GgmlDType,
    n: usize,
    k: usize,
    x: &CudaStorage,
    x_off: usize,
    rows: usize,
) -> Result<CudaStorage> {
    use crate::backend::BackendStorage;
    let Some(d) = decoder(wtype) else {
        bail!("w8a16 tile16: unsupported weight type {wtype:?}")
    };
    if rows == 0 || rows > TILE16_MAX_ROWS {
        bail!("w8a16 tile16: {rows} rows (expected 1..={TILE16_MAX_ROWS})")
    }
    if k == 0 || !k.is_multiple_of(d.qk) || n == 0 || n > i32::MAX as usize {
        bail!("w8a16 tile16: unsupported shape n={n} k={k} for {wtype:?}")
    }
    let dt_code = dtype_code(x.dtype())?;
    if (x_off * x.dtype().size_in_bytes()) % 16 != 0 {
        bail!("w8a16 tile16: input offset {x_off} is not 16 byte aligned")
    }
    let row_bytes = (k / d.qk * wtype.type_size()) as i64;
    let key = pack_key(9, ggml_code(wtype), dt_code, 0, 0, 0, 0);
    let f = cached_func(dev, key, || {
        let (xs, xc) = elem_ctype(x.dtype())?;
        let name = format!("w8a16_tile16_{}_{xs}", d.sfx);
        let inst = format!("W8A16_TILE16_KERNEL({name}, {}, {xc})", d.ty);
        Ok((name, inst))
    })?;
    let lc = LaunchConfig {
        grid_dim: (n.div_ceil(4) as u32, rows.div_ceil(16) as u32, 1),
        block_dim: (32, 4, 1),
        shared_mem_bytes: 0,
    };
    let (k_i, n_i, rows_i) = (k as i32, n as i32, rows as i32);
    macro_rules! launch {
        ($s:expr, $t:ty) => {{
            let xv = $s.slice(x_off..x_off + rows * k);
            let mut out = unsafe { dev.alloc::<$t>(rows * n)? };
            let stream = dev.cuda_stream();
            let mut b = stream.launch_builder(&f);
            b.arg(w)
                .arg(&xv)
                .arg(&mut out)
                .arg(&k_i)
                .arg(&n_i)
                .arg(&rows_i)
                .arg(&row_bytes);
            unsafe { b.launch(lc) }.w()?;
            Ok(CudaStorage::wrap_cuda_slice(out, dev.clone()))
        }};
    }
    match &x.slice {
        CudaStorageSlice::F32(s) => launch!(s, f32),
        CudaStorageSlice::F16(s) => launch!(s, half::f16),
        CudaStorageSlice::BF16(s) => launch!(s, half::bf16),
        _ => bail!("w8a16 tile16: unsupported input dtype {:?}", x.dtype()),
    }
}

/// Single-rounding dual-projection SwiGLU `y = silu(x @ W_gate^T) * (x @ W_up^T)` for `rows <= 8`.
#[allow(clippy::too_many_arguments)]
pub fn gate_up_silu_mv(
    dev: &CudaDevice,
    w_gate: &CudaSlice<u8>,
    w_up: &CudaSlice<u8>,
    wtype: GgmlDType,
    n: usize,
    k: usize,
    x: &CudaStorage,
    x_off: usize,
    rows: usize,
) -> Result<CudaStorage> {
    use crate::backend::BackendStorage;
    let Some(d) = decoder(wtype) else {
        bail!("w8a16 gate_up_silu_mv: unsupported weight type {wtype:?}")
    };
    if rows == 0 || rows > MV_MAX_ROWS {
        bail!("w8a16 gate_up_silu_mv: {rows} rows (expected 1..={MV_MAX_ROWS})")
    }
    if k == 0 || !k.is_multiple_of(d.qk) || n == 0 || n > i32::MAX as usize {
        bail!("w8a16 gate_up_silu_mv: unsupported shape n={n} k={k} for {wtype:?}")
    }
    let dt_code = dtype_code(x.dtype())?;
    if (x_off * x.dtype().size_in_bytes()) % 16 != 0 {
        bail!("w8a16 gate_up_silu_mv: input offset {x_off} is not 16 byte aligned")
    }
    let row_bytes = (k / d.qk * wtype.type_size()) as i64;
    let max_m = if rows == 1 { 1 } else { 8 };
    let key = pack_key(10, ggml_code(wtype), dt_code, max_m as u8, 0, 0, 0);
    let f = cached_func(dev, key, || {
        let (xs, xc) = elem_ctype(x.dtype())?;
        let name = format!("w8a16_gus{max_m}_{}_{xs}", d.sfx);
        let inst = format!(
            "W8A16_GATE_UP_SILU_KERNEL({name}, {}, {xc}, {max_m})",
            d.ty
        );
        Ok((name, inst))
    })?;
    let lc = LaunchConfig {
        grid_dim: (n.div_ceil(4) as u32, 1, 1),
        block_dim: (32, 4, 1),
        shared_mem_bytes: 0,
    };
    let (k_i, n_i, rows_i) = (k as i32, n as i32, rows as i32);
    macro_rules! launch {
        ($s:expr, $t:ty) => {{
            let xv = $s.slice(x_off..x_off + rows * k);
            let mut out = unsafe { dev.alloc::<$t>(rows * n)? };
            let stream = dev.cuda_stream();
            let mut b = stream.launch_builder(&f);
            b.arg(w_gate)
                .arg(w_up)
                .arg(&xv)
                .arg(&mut out)
                .arg(&k_i)
                .arg(&n_i)
                .arg(&rows_i)
                .arg(&row_bytes);
            unsafe { b.launch(lc) }.w()?;
            Ok(CudaStorage::wrap_cuda_slice(out, dev.clone()))
        }};
    }
    match &x.slice {
        CudaStorageSlice::F32(s) => launch!(s, f32),
        CudaStorageSlice::F16(s) => launch!(s, half::f16),
        CudaStorageSlice::BF16(s) => launch!(s, half::bf16),
        _ => bail!(
            "w8a16 gate_up_silu_mv: unsupported input dtype {:?}",
            x.dtype()
        ),
    }
}

/// Dequantizes `elems` weights of type `wtype` starting at `w` into pre-allocated device pointer
/// `out_ptr` (holding at least `elems` elements of `out` dtype). Only supports GGML block types with
/// a direct decoder (`Q8_0`, `Q4_0`, `Q4K`, `Q5K`, `Q6K`).
pub fn dequantize_blocks_into_ptr(
    dev: &CudaDevice,
    w: &CudaView<u8>,
    wtype: GgmlDType,
    elems: usize,
    out: DType,
    out_ptr: u64,
) -> Result<()> {
    let Some(d) = decoder(wtype) else {
        bail!("w8a16 dequantize_blocks_into_ptr: unsupported weight type {wtype:?}")
    };
    if !elems.is_multiple_of(d.qk) {
        bail!(
            "w8a16 dequantize: {elems} elements is not a multiple of {}",
            d.qk
        )
    }
    let nblocks = elems / d.qk;
    if w.len() < nblocks * wtype.type_size() {
        bail!(
            "w8a16 dequantize: {} bytes for {elems} {wtype:?} weights",
            w.len()
        )
    }
    if nblocks == 0 {
        return Ok(());
    }
    let (osfx, octype) = elem_ctype(out)?;
    let out_code = dtype_code(out)?;
    let key = pack_key(2, ggml_code(wtype), out_code, 0, 0, 0, 0);
    let f = cached_func(dev, key, || {
        let name = format!("w8a16_dq_{}_{osfx}", d.sfx);
        let inst = format!("W8A16_DQ_KERNEL({name}, {}, {octype})", d.ty);
        Ok((name, inst))
    })?;
    let threads = 256;
    let lc = LaunchConfig {
        grid_dim: (grid_1d(nblocks * d.tasks, threads), 1, 1),
        block_dim: (threads as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let nb = nblocks as i64;
    let stream = dev.cuda_stream();
    let mut b = stream.launch_builder(&f);
    b.arg(w).arg(&out_ptr).arg(&nb);
    unsafe { b.launch(lc) }.w()?;
    Ok(())
}

/// Dequantizes `elems` weights of type `wtype` starting at the (block aligned) start of `w`
/// into a fresh buffer of `out` dtype (f32 / f16 / bf16), on the device.
pub fn dequantize(
    dev: &CudaDevice,
    w: &CudaView<u8>,
    wtype: GgmlDType,
    elems: usize,
    out: DType,
) -> Result<CudaStorage> {
    let (osfx, octype) = elem_ctype(out)?;
    macro_rules! alloc_out {
        ($body:ident) => {
            match out {
                DType::F32 => $body!(f32),
                DType::F16 => $body!(half::f16),
                _ => $body!(half::bf16),
            }
        };
    }
    if decoder(wtype).is_some() {
        use cudarc::driver::DevicePtrMut;
        let stream = dev.cuda_stream();
        macro_rules! run {
            ($t:ty) => {{
                let mut y = unsafe { dev.alloc::<$t>(elems.max(1))? };
                if elems > 0 {
                    let (out_ptr, _gy) = y.device_ptr_mut(&stream);
                    dequantize_blocks_into_ptr(dev, w, wtype, elems, out, out_ptr)?;
                }
                Ok(CudaStorage::wrap_cuda_slice(y, dev.clone()))
            }};
        }
        return alloc_out!(run);
    }
    let Some((isfx, ictype, idtype)) = ggml_float_ctype(wtype) else {
        bail!("w8a16 dequantize: unsupported weight type {wtype:?}")
    };
    if w.len() < elems * idtype.size_in_bytes() {
        bail!(
            "w8a16 dequantize: {} bytes for {elems} {wtype:?} elements",
            w.len()
        )
    }
    if idtype == out {
        macro_rules! copy {
            ($t:ty) => {{
                // SAFETY: the bytes hold `elems` values of this type (checked above).
                let src = unsafe { w.transmute::<$t>(elems) }
                    .ok_or_else(|| crate::Error::Msg("w8a16 dequantize: bad view".into()))?;
                // SAFETY: filled by the copy below.
                let mut y = unsafe { dev.alloc::<$t>(elems.max(1))? };
                if elems > 0 {
                    dev.memcpy_dtod(&src, &mut y.slice_mut(..elems))?;
                }
                Ok(CudaStorage::wrap_cuda_slice(y, dev.clone()))
            }};
        }
        return alloc_out!(copy);
    }
    let out_code = dtype_code(out)?;
    let key = pack_key(3, ggml_code(wtype), out_code, 0, 0, 0, 0);
    let f = cached_func(dev, key, || {
        let name = format!("w8a16_cvt_{isfx}_{osfx}");
        let inst = format!("W8A16_CVT_KERNEL({name}, {ictype}, {octype})");
        Ok((name, inst))
    })?;
    let threads = 256;
    let lc = LaunchConfig {
        grid_dim: (grid_1d(elems, threads), 1, 1),
        block_dim: (threads as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let ne = elems as i64;
    macro_rules! cvt {
        ($t:ty) => {{
            // SAFETY: every output element is written by the kernel.
            let mut y = unsafe { dev.alloc::<$t>(elems.max(1))? };
            if elems > 0 {
                let stream = dev.cuda_stream();
                let mut b = stream.launch_builder(&f);
                b.arg(w).arg(&mut y).arg(&ne);
                // SAFETY: the arguments match W8A16_CVT_KERNEL.
                unsafe { b.launch(lc) }.w()?;
            }
            Ok(CudaStorage::wrap_cuda_slice(y, dev.clone()))
        }};
    }
    alloc_out!(cvt)
}

/// Byte budget of one transient dequantization tile (and of one f32 GEMM tile):
/// `CANDLE_W8A16_DEQUANT_TILE_MB` (default 32) MiB.
pub(crate) fn dequant_tile_bytes() -> usize {
    static TILE_BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *TILE_BYTES.get_or_init(|| {
        std::env::var("CANDLE_W8A16_DEQUANT_TILE_MB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&mb| mb > 0)
            .unwrap_or(32)
            << 20
    })
}

/// Rows of an `(n, k)` weight dequantized at once by the GEMM path of `forward_exact`
/// (`CANDLE_W8A16_DEQUANT_TILE_MB`, default 32 MiB, of `dtype` values), at least one row.
pub fn dequant_tile_rows(k: usize, dtype: DType) -> usize {
    (dequant_tile_bytes() / (k.max(1) * dtype.size_in_bytes())).max(1)
}

/// How [`gemm_tiles`] issues f16 / bf16 GEMMs (`CANDLE_W8A16_PREFILL_GEMM`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillGemm {
    /// Default (`exact`): f16 / bf16 output, f32 compute, and the cuBLAS math mode
    /// `CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION` for the call, so split-k partial sums
    /// are reduced in f32 and every output is the f32 dot product rounded once.
    Exact,
    /// `staged`: each tile GEMM writes an f32 buffer that a small kernel rounds into the
    /// output (same numerics as `Exact`, one extra buffer and kernel per tile).
    Staged,
    /// `matmul`: the exact cuBLAS call `Tensor::matmul` issues (bit identical to a dense layer
    /// holding the dequantized weight, including the reduced precision split-k reductions
    /// cuBLAS may pick). Only for weights that fit one tile; several tiles use `Exact`.
    Matmul,
}

/// The f16 / bf16 prefill GEMM mode from `CANDLE_W8A16_PREFILL_GEMM` (`exact`, `staged` or
/// `matmul`; default `exact`).
pub fn prefill_gemm_mode() -> PrefillGemm {
    static MODE: std::sync::OnceLock<PrefillGemm> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("CANDLE_W8A16_PREFILL_GEMM")
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
        {
            Ok("matmul") => PrefillGemm::Matmul,
            Ok("staged") => PrefillGemm::Staged,
            _ => PrefillGemm::Exact,
        }
    })
}

/// Best Tensor Core operand dtype for `M > 8` tiled GEMM on `dev`:
/// * `sm_80+` (Ampere/Ada/Hopper/Blackwell): `BF16` (wide dynamic range matches BF16-trained weights, zero FP16 > 65504 overflow)
/// * `sm_75` (Turing): `F16` Tensor Core
/// * `< sm_75`: `F32` (no Tensor Core fallback)
pub fn tensor_core_gemm_dtype(dev: &CudaDevice) -> DType {
    let (major, minor) = dev.compute_cap();
    if major >= 8 {
        DType::BF16
    } else if major == 7 && minor >= 5 {
        DType::F16
    } else {
        DType::F32
    }
}

/// Workspace-reusing variant of [`gemm_tiles_f32_out`]: `fill_tile(row0, nrows, dst_ptr)` writes
/// each tile directly into `dev.workspaces()` slot `"w8a16_dq_tile"`, zeroing per-layer allocs.
#[allow(clippy::too_many_arguments)]
pub fn gemm_tiles_f32_out_ws(
    dev: &CudaDevice,
    x: &CudaStorage,
    x_off: usize,
    rows: usize,
    n: usize,
    k: usize,
    tile_rows: usize,
    mut fill_tile: impl FnMut(usize, usize, u64) -> Result<()>,
) -> Result<CudaStorage> {
    use crate::backend::BackendStorage;
    use cudarc::driver::{DevicePtr, DevicePtrMut};
    let dtype = x.dtype();
    if !matches!(dtype, DType::F16 | DType::BF16) {
        bail!("w8a16 gemm_tiles_f32_out_ws: expected F16/BF16 input, got {dtype:?}");
    }
    if rows == 0 || n == 0 || k == 0 || tile_rows == 0 {
        bail!("w8a16 gemm_tiles_f32_out_ws: empty problem rows={rows} n={n} k={k} tile={tile_rows}");
    }
    let max = i32::MAX as usize;
    if rows > max || n > max || k > max {
        bail!("w8a16 gemm_tiles_f32_out_ws: shape rows={rows} n={n} k={k} too large");
    }
    let tile_bytes = tile_rows * k * dtype.size_in_bytes();
    let stream = dev.cuda_stream();
    macro_rules! run_tc {
        ($s:expr) => {{
            let xv = $s.slice(x_off..x_off + rows * k);
            let mut out = unsafe { dev.alloc::<f32>(rows * n)? };
            let mut ws = dev.workspaces();
            let tile_ptr = ws.ensure(dev, "w8a16_dq_tile", tile_bytes)?;
            let mut n0 = 0usize;
            while n0 < n {
                let tn = tile_rows.min(n - n0);
                fill_tile(n0, tn, tile_ptr)?;
                let (b, _gb) = xv.device_ptr(&stream);
                let (c, _gc) = out.device_ptr_mut(&stream);
                let c = c + (n0 * std::mem::size_of::<f32>()) as u64;
                unsafe { gemm_ex(dev, dtype, GemmKind::F32Out, tn, rows, k, tile_ptr, b, c, n) }?;
                n0 += tn;
            }
            drop(ws);
            Ok(CudaStorage::wrap_cuda_slice(out, dev.clone()))
        }};
    }
    match &x.slice {
        CudaStorageSlice::F16(s) => run_tc!(s),
        CudaStorageSlice::BF16(s) => run_tc!(s),
        _ => unreachable!(),
    }
}

/// Workspace-reusing variant of [`gemm_tiles`]: `fill_tile(row0, nrows, dst_ptr)` writes each
/// dequantized tile directly into `dev.workspaces()` slot `"w8a16_dq_tile"`, eliminating per-layer
/// 32 MiB `cuMemAlloc`/`cuMemFree` stalls on Windows WDDM and Linux drivers.
#[allow(clippy::too_many_arguments)]
pub fn gemm_tiles_ws(
    dev: &CudaDevice,
    x: &CudaStorage,
    x_off: usize,
    rows: usize,
    n: usize,
    k: usize,
    tile_rows: usize,
    mut fill_tile: impl FnMut(usize, usize, u64) -> Result<()>,
) -> Result<CudaStorage> {
    use crate::backend::BackendStorage;
    use cudarc::driver::{DevicePtr, DevicePtrMut};
    let dtype = x.dtype();
    if rows == 0 || n == 0 || k == 0 || tile_rows == 0 {
        bail!("w8a16 gemm_tiles_ws: empty problem rows={rows} n={n} k={k} tile={tile_rows}")
    }
    let max = i32::MAX as usize;
    if rows > max || n > max || k > max {
        bail!("w8a16 gemm_tiles_ws: shape rows={rows} n={n} k={k} too large")
    }
    let kind = match prefill_gemm_mode() {
        PrefillGemm::Matmul if tile_rows >= n => GemmKind::Matmul,
        PrefillGemm::Staged if dtype != DType::F32 => GemmKind::F32Out,
        _ => GemmKind::Exact,
    };
    let tile_rows = if kind == GemmKind::F32Out {
        tile_rows.min((dequant_tile_bytes() / (rows * 4)).max(1))
    } else {
        tile_rows
    };
    let cvt = if kind == GemmKind::F32Out {
        let dt_code = dtype_code(dtype)?;
        let key = pack_key(4, dt_code, 0, 0, 0, 0, 0);
        Some(cached_func(dev, key, || {
            let (osfx, octype) = elem_ctype(dtype)?;
            let name = format!("w8a16_cvt2d_f32_{osfx}");
            let inst = format!("W8A16_CVT2D_KERNEL({name}, {octype})");
            Ok((name, inst))
        })?)
    } else {
        None
    };
    let tile_bytes = tile_rows * k * dtype.size_in_bytes();
    let stream = dev.cuda_stream();
    macro_rules! run {
        ($s:expr, $t:ty) => {{
            let xv = $s.slice(x_off..x_off + rows * k);
            let mut out = unsafe { dev.alloc::<$t>(rows * n)? };
            let mut ws = dev.workspaces();
            let tile_ptr = ws.ensure(dev, "w8a16_dq_tile", tile_bytes)?;
            let mut n0 = 0usize;
            while n0 < n {
                let tn = tile_rows.min(n - n0);
                fill_tile(n0, tn, tile_ptr)?;
                if let Some(cvt) = &cvt {
                    let acc_ptr = ws.ensure(dev, "w8a16_gemm_f32_acc", rows * tn * 4)?;
                    let tile_ptr = ws.ensure(dev, "w8a16_dq_tile", tile_bytes)?;
                    let (b, _gb) = xv.device_ptr(&stream);
                    unsafe { gemm_ex(dev, dtype, kind, tn, rows, k, tile_ptr, b, acc_ptr, tn) }?;
                    let mut dst = out.slice_mut(n0..);
                    let (rows_i, tn_i, ld) = (rows as i32, tn as i32, n as i64);
                    let lc = LaunchConfig {
                        grid_dim: (grid_1d(rows * tn, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut b = stream.launch_builder(cvt);
                    b.arg(&acc_ptr)
                        .arg(&mut dst)
                        .arg(&rows_i)
                        .arg(&tn_i)
                        .arg(&ld);
                    unsafe { b.launch(lc) }.w()?;
                } else {
                    let (b, _gb) = xv.device_ptr(&stream);
                    let (c, _gc) = out.device_ptr_mut(&stream);
                    let c = c + (n0 * std::mem::size_of::<$t>()) as u64;
                    unsafe { gemm_ex(dev, dtype, kind, tn, rows, k, tile_ptr, b, c, n) }?;
                }
                n0 += tn;
            }
            drop(ws);
            Ok(CudaStorage::wrap_cuda_slice(out, dev.clone()))
        }};
    }
    match &x.slice {
        CudaStorageSlice::F32(s) => run!(s, f32),
        CudaStorageSlice::F16(s) => run!(s, half::f16),
        CudaStorageSlice::BF16(s) => run!(s, half::bf16),
        _ => bail!("w8a16 gemm_tiles_ws: unsupported input dtype {dtype:?}"),
    }
}

/// `y = x · Wᵀ` in `F32` for `F16` / `BF16` input `x [rows × k]` and weight tiles
/// `tile(row0, nrows)` produced in the same 16-bit dtype as `x`, using `CUBLAS_COMPUTE_32F`
/// Tensor Core GEMM (`GemmKind::F32Out`) with `exact_blas()` (no reduced-precision split-k).
#[allow(clippy::too_many_arguments)]
pub fn gemm_tiles_f32_out(
    dev: &CudaDevice,
    x: &CudaStorage,
    x_off: usize,
    rows: usize,
    n: usize,
    k: usize,
    tile_rows: usize,
    mut tile: impl FnMut(usize, usize) -> Result<CudaStorage>,
) -> Result<CudaStorage> {
    use crate::backend::BackendStorage;
    use cudarc::driver::{DevicePtr, DevicePtrMut};
    let dtype = x.dtype();
    if !matches!(dtype, DType::F16 | DType::BF16) {
        bail!("w8a16 gemm_tiles_f32_out: expected F16/BF16 input, got {dtype:?}");
    }
    if rows == 0 || n == 0 || k == 0 || tile_rows == 0 {
        bail!("w8a16 gemm_tiles_f32_out: empty problem rows={rows} n={n} k={k} tile={tile_rows}");
    }
    let max = i32::MAX as usize;
    if rows > max || n > max || k > max {
        bail!("w8a16 gemm_tiles_f32_out: shape rows={rows} n={n} k={k} too large");
    }
    let stream = dev.cuda_stream();
    macro_rules! run_tc {
        ($s:expr, $variant:ident) => {{
            let xv = $s.slice(x_off..x_off + rows * k);
            let mut out = unsafe { dev.alloc::<f32>(rows * n)? };
            let mut n0 = 0usize;
            while n0 < n {
                let tn = tile_rows.min(n - n0);
                let w = tile(n0, tn)?;
                let CudaStorageSlice::$variant(wv) = &w.slice else {
                    bail!(
                        "w8a16 gemm_tiles_f32_out: weight tile is {:?}, expected {dtype:?}",
                        w.dtype()
                    )
                };
                if wv.len() < tn * k {
                    bail!(
                        "w8a16 gemm_tiles_f32_out: weight tile has {} values, expected {}",
                        wv.len(),
                        tn * k
                    )
                }
                {
                    let (a, _ga) = wv.device_ptr(&stream);
                    let (b, _gb) = xv.device_ptr(&stream);
                    let (c, _gc) = out.device_ptr_mut(&stream);
                    let c = c + (n0 * std::mem::size_of::<f32>()) as u64;
                    unsafe { gemm_ex(dev, dtype, GemmKind::F32Out, tn, rows, k, a, b, c, n) }?;
                }
                drop(w);
                n0 += tn;
            }
            Ok(CudaStorage::wrap_cuda_slice(out, dev.clone()))
        }};
    }
    match &x.slice {
        CudaStorageSlice::F16(s) => run_tc!(s, F16),
        CudaStorageSlice::BF16(s) => run_tc!(s, BF16),
        _ => unreachable!(),
    }
}

/// `y = x · Wᵀ` for the `rows × k` contiguous input `x` starting at element `x_off` and an
/// `n × k` weight produced by `tile(row0, nrows)` as dense row tiles of at most `tile_rows`
/// rows in the dtype of `x` (f32 / f16 / bf16). A tile is freed (stream ordered) as soon as its
/// GEMM is queued, so at most one tile is alive. Each tile GEMM writes its columns
/// `row0..row0 + nrows` of the output directly (ldc = n) except in the `staged` mode.
///
/// * f16 / bf16, default ([`PrefillGemm::Exact`]): f32 compute with
///   `CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION`, so every output is the f32 dot product
///   rounded once. A plain f16 / bf16 cuBLAS GEMM (what `Tensor::matmul` issues) can pick
///   split-k kernels that reduce partial sums in the output type: on an RTX 3050 the Qwen3
///   `down` projection (1024 x 3072) at 256 rows and skinny shapes (256 x 1024 at 9 rows) come
///   out with errors of 30-130 output ulps that way.
/// * f16 / bf16, `CANDLE_W8A16_PREFILL_GEMM=staged`: f32 output tiles rounded by a small kernel
///   (same numerics as the default, extra buffer and kernel).
/// * f16 / bf16, `CANDLE_W8A16_PREFILL_GEMM=matmul` and a single tile: the exact cuBLAS call
///   `Tensor::matmul` issues for `x.matmul(&w.t())`, i.e. bit identical to the dense
///   dequantize-to-bf16 layer (including its split-k behaviour). Several tiles use the default.
/// * f32: f32 compute (no TF32), except in the `matmul` mode, which mirrors `Tensor::matmul`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_tiles(
    dev: &CudaDevice,
    x: &CudaStorage,
    x_off: usize,
    rows: usize,
    n: usize,
    k: usize,
    tile_rows: usize,
    mut tile: impl FnMut(usize, usize) -> Result<CudaStorage>,
) -> Result<CudaStorage> {
    use crate::backend::BackendStorage;
    use cudarc::driver::{DevicePtr, DevicePtrMut};
    let dtype = x.dtype();
    if rows == 0 || n == 0 || k == 0 || tile_rows == 0 {
        bail!("w8a16 gemm: empty problem rows={rows} n={n} k={k} tile={tile_rows}")
    }
    let max = i32::MAX as usize;
    if rows > max || n > max || k > max {
        bail!("w8a16 gemm: shape rows={rows} n={n} k={k} too large")
    }
    let kind = match prefill_gemm_mode() {
        PrefillGemm::Matmul if tile_rows >= n => GemmKind::Matmul,
        PrefillGemm::Staged if dtype != DType::F32 => GemmKind::F32Out,
        _ => GemmKind::Exact,
    };
    // Staged: f32 GEMM output tiles, bounded by the same byte budget.
    let tile_rows = if kind == GemmKind::F32Out {
        tile_rows.min((dequant_tile_bytes() / (rows * 4)).max(1))
    } else {
        tile_rows
    };
    let cvt = if kind == GemmKind::F32Out {
        let dt_code = dtype_code(dtype)?;
        let key = pack_key(4, dt_code, 0, 0, 0, 0, 0);
        Some(cached_func(dev, key, || {
            let (osfx, octype) = elem_ctype(dtype)?;
            let name = format!("w8a16_cvt2d_f32_{osfx}");
            let inst = format!("W8A16_CVT2D_KERNEL({name}, {octype})");
            Ok((name, inst))
        })?)
    } else {
        None
    };
    let stream = dev.cuda_stream();
    macro_rules! run {
        ($s:expr, $t:ty, $variant:ident) => {{
            let xv = $s.slice(x_off..x_off + rows * k);
            // SAFETY: every output column is written by exactly one tile below.
            let mut out = unsafe { dev.alloc::<$t>(rows * n)? };
            let mut n0 = 0;
            while n0 < n {
                let tn = tile_rows.min(n - n0);
                let w = tile(n0, tn)?;
                let CudaStorageSlice::$variant(wv) = &w.slice else {
                    bail!(
                        "w8a16 gemm: weight tile is {:?}, expected {dtype:?}",
                        w.dtype()
                    )
                };
                if wv.len() < tn * k {
                    bail!(
                        "w8a16 gemm: weight tile has {} values, expected {}",
                        wv.len(),
                        tn * k
                    )
                }
                if let Some(cvt) = &cvt {
                    // SAFETY: fully written by the GEMM below.
                    let mut acc = unsafe { dev.alloc::<f32>(rows * tn)? };
                    {
                        let (a, _ga) = wv.device_ptr(&stream);
                        let (b, _gb) = xv.device_ptr(&stream);
                        let (c, _gc) = acc.device_ptr_mut(&stream);
                        // SAFETY: a = tn × k tile, b = rows × k input, c = rows × tn f32 buffer.
                        unsafe { gemm_ex(dev, dtype, kind, tn, rows, k, a, b, c, tn) }?;
                    }
                    let mut dst = out.slice_mut(n0..);
                    let (rows_i, tn_i, ld) = (rows as i32, tn as i32, n as i64);
                    let lc = LaunchConfig {
                        grid_dim: (grid_1d(rows * tn, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut b = stream.launch_builder(cvt);
                    b.arg(&acc).arg(&mut dst).arg(&rows_i).arg(&tn_i).arg(&ld);
                    // SAFETY: the arguments match W8A16_CVT2D_KERNEL; `dst` holds rows rows of
                    // n values from column n0 (the last row ends at column n0 + tn <= n).
                    unsafe { b.launch(lc) }.w()?;
                } else {
                    let (a, _ga) = wv.device_ptr(&stream);
                    let (b, _gb) = xv.device_ptr(&stream);
                    let (c, _gc) = out.device_ptr_mut(&stream);
                    let c = c + (n0 * std::mem::size_of::<$t>()) as u64;
                    // SAFETY: a = tn × k weight tile, b = rows × k input, c = column n0 of the
                    // rows × n output (ldc = n); all three live until the call is queued.
                    // Exact F16/BF16 calls dispatch through `dev.exact_blas()` (immutable handle
                    // with `CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION` set once), zeroing
                    // per-GEMM mutex locking and math-mode toggle overhead.
                    unsafe { gemm_ex(dev, dtype, kind, tn, rows, k, a, b, c, n) }?;
                }
                drop(w);
                n0 += tn;
            }
            Ok(CudaStorage::wrap_cuda_slice(out, dev.clone()))
        }};
    }
    match &x.slice {
        CudaStorageSlice::F32(s) => run!(s, f32, F32),
        CudaStorageSlice::F16(s) => run!(s, half::f16, F16),
        CudaStorageSlice::BF16(s) => run!(s, half::bf16, BF16),
        _ => bail!("w8a16 gemm: unsupported input dtype {dtype:?}"),
    }
}

/// cuBLAS configuration of one [`gemm_ex`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GemmKind {
    /// C has the input dtype; issued exactly like `cuda_backend::gemm_strided_batched_*` for a
    /// 2D `Tensor::matmul` (batch 1, same strides, `CUBLAS_GEMM_DEFAULT_TENSOR_OP`, f32 compute
    /// unless the matching `gemm_reduced_precision_*` flag is set).
    Matmul,
    /// C has the input dtype, f32 compute regardless of the reduced precision flags (the
    /// caller also forbids reduced precision split-k reductions, see [`with_f32_reductions`]).
    Exact,
    /// C is f32, f32 compute.
    F32Out,
}

/// Column-major `C[tn × rows] = A[k × tn]ᵀ · B[k × rows]` (i.e. row-major
/// `y[rows × tn] = x[rows × k] · w[tn × k]ᵀ`) with leading dimension `ldc`; A and B have type
/// `dtype`, C and the compute type follow `kind`.
///
/// # Safety
/// `a`, `b` and `c` must be device pointers covering the described matrices.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_ex(
    dev: &CudaDevice,
    dtype: DType,
    kind: GemmKind,
    tn: usize,
    rows: usize,
    k: usize,
    a: u64,
    b: u64,
    c: u64,
    ldc: usize,
) -> Result<()> {
    use crate::cuda_backend::{
        gemm_reduced_precision_bf16, gemm_reduced_precision_f16, gemm_reduced_precision_f32,
    };
    use cudarc::cublas::sys;
    use std::ffi::c_void;
    let (one_f32, zero_f32) = (1f32, 0f32);
    let (one_f16, zero_f16) = (half::f16::ONE, half::f16::ZERO);
    let f32s = (
        &one_f32 as *const f32 as *const c_void,
        &zero_f32 as *const f32 as *const c_void,
    );
    let c32 = sys::cublasComputeType_t::CUBLAS_COMPUTE_32F;
    let mirror = kind == GemmKind::Matmul;
    let (data_type, compute, (alpha, beta)) = match dtype {
        DType::F32 => (
            sys::cudaDataType_t::CUDA_R_32F,
            if mirror && gemm_reduced_precision_f32() {
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_TF32
            } else {
                c32
            },
            f32s,
        ),
        DType::F16 if mirror && gemm_reduced_precision_f16() => (
            sys::cudaDataType_t::CUDA_R_16F,
            sys::cublasComputeType_t::CUBLAS_COMPUTE_16F,
            (
                &one_f16 as *const half::f16 as *const c_void,
                &zero_f16 as *const half::f16 as *const c_void,
            ),
        ),
        DType::F16 => (sys::cudaDataType_t::CUDA_R_16F, c32, f32s),
        DType::BF16 => (
            sys::cudaDataType_t::CUDA_R_16BF,
            if mirror && gemm_reduced_precision_bf16() {
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_16BF
            } else {
                c32
            },
            f32s,
        ),
        d => bail!("w8a16 gemm: unsupported dtype {d:?}"),
    };
    let c_type = if kind == GemmKind::F32Out {
        sys::cudaDataType_t::CUDA_R_32F
    } else {
        data_type
    };
    let (tn_i, rows_i, k_i) = (tn as i32, rows as i32, k as i32);
    let exact_handle_guard;
    let blas_handle = if matches!(kind, GemmKind::Exact | GemmKind::F32Out) && dtype != DType::F32 {
        exact_handle_guard = dev.exact_blas()?;
        *exact_handle_guard.handle()
    } else {
        *dev.blas.handle()
    };
    cudarc::cublas::result::gemm_strided_batched_ex(
        blas_handle,
        sys::cublasOperation_t::CUBLAS_OP_T,
        sys::cublasOperation_t::CUBLAS_OP_N,
        tn_i,
        rows_i,
        k_i,
        alpha,
        a as *const _,
        data_type,
        k_i,
        (tn * k) as i64,
        b as *const _,
        data_type,
        k_i,
        (rows * k) as i64,
        beta,
        c as *mut _,
        c_type,
        ldc as i32,
        (rows * tn) as i64,
        1,
        compute,
        sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    )
    .w()
}

/// Exact weight-only indexed MoE matvec on CUDA (`Q8_0`, `Q4_0`, `Q4K`, `Q5K`, `Q6K`,
/// activations `F32` / `F16` / `BF16`, zero activation quantization).
#[allow(clippy::too_many_arguments)]
pub fn indexed_moe(
    dev: &CudaDevice,
    w: &CudaSlice<u8>,
    wtype: GgmlDType,
    num_experts: usize,
    n: usize,
    k: usize,
    x: &CudaStorage,
    x_off: usize,
    ids: &CudaSlice<u32>,
    ids_off: usize,
    batch: usize,
    topk: usize,
    x_has_topk: bool,
) -> Result<CudaStorage> {
    use crate::backend::BackendStorage;
    let Some(d) = decoder(wtype) else {
        bail!("w8a16 indexed_moe: unsupported weight type {wtype:?}")
    };
    if k == 0 || !k.is_multiple_of(d.qk) || n == 0 || num_experts == 0 {
        bail!("w8a16 indexed_moe: unsupported shape ({num_experts}, {n}, {k}) for {wtype:?}")
    }
    let x_dt_code = dtype_code(x.dtype())?;
    if (x_off * x.dtype().size_in_bytes()) % 16 != 0 {
        bail!("w8a16 indexed_moe: input offset {x_off} is not 16 byte aligned")
    }
    let row_bytes = (k / d.qk * wtype.type_size()) as i64;
    let expert_bytes = row_bytes * (n as i64);
    let key = pack_key(5, ggml_code(wtype), x_dt_code, 0, 0, 0, 0);
    let f = cached_func(dev, key, || {
        let (xs, xc) = elem_ctype(x.dtype())?;
        let name = format!("w8a16_moe_{}_{xs}", d.sfx);
        let inst = format!("W8A16_MOE_KERNEL({name}, {}, {xc})", d.ty);
        Ok((name, inst))
    })?;
    let total_slots = batch * topk;
    let lc = LaunchConfig {
        grid_dim: (n.div_ceil(4) as u32, total_slots as u32, 1),
        block_dim: (32, 4, 1),
        shared_mem_bytes: 0,
    };
    let (k_i, n_i, topk_i, xht_i) = (k as i32, n as i32, topk as i32, i32::from(x_has_topk));
    let id_v = ids.slice(ids_off..ids_off + total_slots);
    let x_rows = if x_has_topk { total_slots } else { batch };
    macro_rules! launch {
        ($s:expr, $t:ty) => {{
            let xv = $s.slice(x_off..x_off + x_rows * k);
            let mut out = unsafe { dev.alloc::<$t>(total_slots * n)? };
            let stream = dev.cuda_stream();
            let mut b = stream.launch_builder(&f);
            b.arg(w)
                .arg(&xv)
                .arg(&id_v)
                .arg(&mut out)
                .arg(&k_i)
                .arg(&n_i)
                .arg(&topk_i)
                .arg(&xht_i)
                .arg(&row_bytes)
                .arg(&expert_bytes);
            unsafe { b.launch(lc) }.w()?;
            Ok(CudaStorage::wrap_cuda_slice(out, dev.clone()))
        }};
    }
    match &x.slice {
        CudaStorageSlice::F32(s) => launch!(s, f32),
        CudaStorageSlice::F16(s) => launch!(s, half::f16),
        CudaStorageSlice::BF16(s) => launch!(s, half::bf16),
        _ => bail!("w8a16 indexed_moe: unsupported input dtype {:?}", x.dtype()),
    }
}

/// Compiles and returns the Quantized Mode A `lm_head` Stage-1 kernel (`w8a16_lm{1,8}_*`)
/// on CUDA from the shared `kernels/w8a16_impl.h` source.
pub fn lm_stage1_quant_func(
    dev: &CudaDevice,
    wtype: GgmlDType,
    dtype: DType,
    m: usize,
) -> Result<CudaFunction> {
    let Some(d) = decoder(wtype) else {
        bail!("w8a16 lm_stage1_quant: unsupported weight type {wtype:?}")
    };
    let dt_code = dtype_code(dtype)?;
    let max_m = if m <= 1 { 1 } else { 8 };
    let key = pack_key(6, ggml_code(wtype), dt_code, max_m as u8, 0, 0, 0);
    cached_func(dev, key, || {
        let (xs, xc) = elem_ctype(dtype)?;
        let name = format!("w8a16_lm{max_m}_{}_{xs}", d.sfx);
        let inst = format!("W8A16_LM_QUANT_KERNEL({name}, {}, {xc}, {max_m})", d.ty);
        Ok((name, inst))
    })
}

/// Returns `(warps_per_row, rows_per_block)` for NVFP4 (`k/16` tasks) or NVFP8 (`k/8` tasks).
pub fn nvfp_mv_config(is_fp4: bool, k: usize) -> (usize, usize) {
    let tasks = if is_fp4 { k / 16 } else { k / 8 };
    let wpr = if tasks >= 512 {
        4
    } else if tasks >= 256 {
        2
    } else {
        1
    };
    (wpr, 4 / wpr)
}

/// Planar NVFP4 / NVFP8 exact matvec (`M <= 8`) on CUDA via `kernels/w8a16_impl.h`.
#[allow(clippy::too_many_arguments)]
pub fn nvfp_mv(
    dev: &CudaDevice,
    data: &CudaSlice<u8>,
    bscale_off: usize,
    rscale_off: usize,
    is_fp4: bool,
    k: usize,
    n: usize,
    x: &CudaStorage,
    x_off: usize,
    rows: usize,
) -> Result<CudaStorage> {
    use crate::backend::BackendStorage;
    use cudarc::driver::DevicePtr;
    if rows == 0 || rows > MV_MAX_ROWS {
        bail!("w8a16 nvfp_mv: {rows} rows (expected 1..={MV_MAX_ROWS})")
    }
    let dt_code = dtype_code(x.dtype())?;
    let max_m = if rows == 1 { 1 } else { 8 };
    let (wpr, rpb) = nvfp_mv_config(is_fp4, k);
    let key = pack_key(
        7,
        u8::from(is_fp4),
        dt_code,
        max_m as u8,
        wpr as u8,
        rpb as u8,
        0,
    );
    let f = cached_func(dev, key, || {
        let (xs, xc) = elem_ctype(x.dtype())?;
        let w_sfx = if wpr == 1 {
            String::new()
        } else {
            format!("_w{wpr}")
        };
        if is_fp4 {
            let name = format!("w8a16_nvfp4_mv{max_m}_{xs}{w_sfx}");
            let inst = format!("W8A16_NVFP4_MV_WPR_KERNEL({name}, {xc}, {max_m}, {wpr}, {rpb})");
            Ok((name, inst))
        } else {
            let name = format!("w8a16_nvfp8_mv{max_m}_{xs}{w_sfx}");
            let inst = format!("W8A16_NVFP8_MV_WPR_KERNEL({name}, {xc}, {max_m}, {wpr}, {rpb})");
            Ok((name, inst))
        }
    })?;
    let lc = LaunchConfig {
        grid_dim: (n.div_ceil(rpb) as u32, 1, 1),
        block_dim: (32, wpr as u32, rpb as u32),
        shared_mem_bytes: 0,
    };
    let (k_i, n_i, rows_i) = (k as i32, n as i32, rows as i32);
    let stream = dev.cuda_stream();
    let (base_p, _g_w) = data.device_ptr(&stream);
    let bs_p = base_p + bscale_off as u64;
    let rs_p = base_p + rscale_off as u64;
    macro_rules! launch {
        ($s:expr, $t:ty) => {{
            let xv = $s.slice(x_off..x_off + rows * k);
            let mut out = unsafe { dev.alloc::<$t>(rows * n)? };
            let mut b = stream.launch_builder(&f);
            if is_fp4 {
                b.arg(&base_p).arg(&bs_p).arg(&rs_p);
            } else {
                b.arg(&base_p).arg(&rs_p);
            }
            b.arg(&xv)
                .arg(&mut out)
                .arg(&k_i)
                .arg(&n_i)
                .arg(&rows_i);
            unsafe { b.launch(lc) }.w()?;
            Ok(CudaStorage::wrap_cuda_slice(out, dev.clone()))
        }};
    }
    match &x.slice {
        CudaStorageSlice::F32(s) => launch!(s, f32),
        CudaStorageSlice::F16(s) => launch!(s, half::f16),
        CudaStorageSlice::BF16(s) => launch!(s, half::bf16),
        _ => bail!("w8a16 nvfp_mv: unsupported input dtype {:?}", x.dtype()),
    }
}

/// On-chip fused NVFP4 / NVFP8 tile16 GEMM (`8 < rows <= 16`, `BM = 16`, `BN = 4/block`) on CUDA.
/// Accumulates in exact F32 registers with single rounding on store and zero 32 MiB HBM staging.
#[allow(clippy::too_many_arguments)]
pub fn nvfp_tile16(
    dev: &CudaDevice,
    data: &CudaSlice<u8>,
    bscale_off: usize,
    rscale_off: usize,
    is_fp4: bool,
    k: usize,
    n: usize,
    x: &CudaStorage,
    x_off: usize,
    rows: usize,
) -> Result<CudaStorage> {
    use crate::backend::BackendStorage;
    use cudarc::driver::DevicePtr;
    if rows == 0 || rows > TILE16_MAX_ROWS {
        bail!("w8a16 nvfp_tile16: {rows} rows (expected 1..={TILE16_MAX_ROWS})")
    }
    let dt_code = dtype_code(x.dtype())?;
    let key = pack_key(11, u8::from(is_fp4), dt_code, 0, 0, 0, 0);
    let f = cached_func(dev, key, || {
        let (xs, xc) = elem_ctype(x.dtype())?;
        if is_fp4 {
            let name = format!("w8a16_nvfp4_tile16_{xs}");
            let inst = format!("W8A16_NVFP4_TILE16_KERNEL({name}, {xc})");
            Ok((name, inst))
        } else {
            let name = format!("w8a16_nvfp8_tile16_{xs}");
            let inst = format!("W8A16_NVFP8_TILE16_KERNEL({name}, {xc})");
            Ok((name, inst))
        }
    })?;
    let lc = LaunchConfig {
        grid_dim: (n.div_ceil(4) as u32, rows.div_ceil(16) as u32, 1),
        block_dim: (32, 4, 1),
        shared_mem_bytes: 0,
    };
    let (k_i, n_i, rows_i) = (k as i32, n as i32, rows as i32);
    let stream = dev.cuda_stream();
    let (base_p, _g_w) = data.device_ptr(&stream);
    let bs_p = base_p + bscale_off as u64;
    let rs_p = base_p + rscale_off as u64;
    macro_rules! launch {
        ($s:expr, $t:ty) => {{
            let xv = $s.slice(x_off..x_off + rows * k);
            let mut out = unsafe { dev.alloc::<$t>(rows * n)? };
            let mut b = stream.launch_builder(&f);
            if is_fp4 {
                b.arg(&base_p).arg(&bs_p).arg(&rs_p);
            } else {
                b.arg(&base_p).arg(&rs_p);
            }
            b.arg(&xv)
                .arg(&mut out)
                .arg(&k_i)
                .arg(&n_i)
                .arg(&rows_i);
            unsafe { b.launch(lc) }.w()?;
            Ok(CudaStorage::wrap_cuda_slice(out, dev.clone()))
        }};
    }
    match &x.slice {
        CudaStorageSlice::F32(s) => launch!(s, f32),
        CudaStorageSlice::F16(s) => launch!(s, half::f16),
        CudaStorageSlice::BF16(s) => launch!(s, half::bf16),
        _ => bail!("w8a16 nvfp_tile16: unsupported input dtype {:?}", x.dtype()),
    }
}

/// Fused single-rounding NVFP4 / NVFP8 dual-projection SwiGLU (`rows <= 8`) on CUDA.
#[allow(clippy::too_many_arguments)]
pub fn nvfp_gate_up_silu_mv(
    dev: &CudaDevice,
    data_g: &CudaSlice<u8>,
    bs_off_g: usize,
    rs_off_g: usize,
    data_u: &CudaSlice<u8>,
    bs_off_u: usize,
    rs_off_u: usize,
    is_fp4: bool,
    k: usize,
    n: usize,
    x: &CudaStorage,
    x_off: usize,
    rows: usize,
) -> Result<CudaStorage> {
    use crate::backend::BackendStorage;
    use cudarc::driver::DevicePtr;
    if rows == 0 || rows > MV_MAX_ROWS {
        bail!("w8a16 nvfp_gate_up_silu_mv: {rows} rows (expected 1..={MV_MAX_ROWS})")
    }
    let dt_code = dtype_code(x.dtype())?;
    let max_m = if rows == 1 { 1 } else { 8 };
    let key = pack_key(12, u8::from(is_fp4), dt_code, max_m as u8, 0, 0, 0);
    let f = cached_func(dev, key, || {
        let (xs, xc) = elem_ctype(x.dtype())?;
        if is_fp4 {
            let name = format!("w8a16_nvfp4_gus{max_m}_{xs}");
            let inst = format!("W8A16_NVFP4_GUS_KERNEL({name}, {xc}, {max_m})");
            Ok((name, inst))
        } else {
            let name = format!("w8a16_nvfp8_gus{max_m}_{xs}");
            let inst = format!("W8A16_NVFP8_GUS_KERNEL({name}, {xc}, {max_m})");
            Ok((name, inst))
        }
    })?;
    let lc = LaunchConfig {
        grid_dim: (n.div_ceil(4) as u32, 1, 1),
        block_dim: (32, 4, 1),
        shared_mem_bytes: 0,
    };
    let (k_i, n_i, rows_i) = (k as i32, n as i32, rows as i32);
    let stream = dev.cuda_stream();
    let (gp, _gg) = data_g.device_ptr(&stream);
    let (up, _gu) = data_u.device_ptr(&stream);
    let bsg_p = gp + bs_off_g as u64;
    let rsg_p = gp + rs_off_g as u64;
    let bsu_p = up + bs_off_u as u64;
    let rsu_p = up + rs_off_u as u64;
    macro_rules! launch {
        ($s:expr, $t:ty) => {{
            let xv = $s.slice(x_off..x_off + rows * k);
            let mut out = unsafe { dev.alloc::<$t>(rows * n)? };
            let mut b = stream.launch_builder(&f);
            if is_fp4 {
                b.arg(&gp)
                    .arg(&bsg_p)
                    .arg(&rsg_p)
                    .arg(&up)
                    .arg(&bsu_p)
                    .arg(&rsu_p);
            } else {
                b.arg(&gp).arg(&rsg_p).arg(&up).arg(&rsu_p);
            }
            b.arg(&xv)
                .arg(&mut out)
                .arg(&k_i)
                .arg(&n_i)
                .arg(&rows_i);
            unsafe { b.launch(lc) }.w()?;
            Ok(CudaStorage::wrap_cuda_slice(out, dev.clone()))
        }};
    }
    match &x.slice {
        CudaStorageSlice::F32(s) => launch!(s, f32),
        CudaStorageSlice::F16(s) => launch!(s, half::f16),
        CudaStorageSlice::BF16(s) => launch!(s, half::bf16),
        _ => bail!(
            "w8a16 nvfp_gate_up_silu_mv: unsupported input dtype {:?}",
            x.dtype()
        ),
    }
}

/// Dequantizes NVFP4 / NVFP8 row range `[row0..row0 + nrows)` into a pre-allocated device pointer
/// (typically inside `dev.workspaces()`), eliminating per-tile `dev.alloc` overhead.
#[allow(clippy::too_many_arguments)]
pub fn nvfp_dq_rows_into_ptr(
    dev: &CudaDevice,
    data: &CudaSlice<u8>,
    bscale_off: usize,
    rscale_off: usize,
    is_fp4: bool,
    k: usize,
    row0: usize,
    nrows: usize,
    out_dtype: DType,
    out_ptr: u64,
) -> Result<()> {
    use cudarc::driver::DevicePtr;
    if nrows == 0 || k == 0 {
        return Ok(());
    }
    let dt_code = dtype_code(out_dtype)?;
    let total_work = if is_fp4 {
        nrows * (k / 16)
    } else {
        nrows * (k / 8)
    };
    let key = pack_key(8, u8::from(is_fp4), dt_code, 0, 0, 0, 0);
    let f = cached_func(dev, key, || {
        let (osfx, octype) = elem_ctype(out_dtype)?;
        if is_fp4 {
            let name = format!("w8a16_nvfp4_dq_{osfx}");
            let inst = format!("W8A16_NVFP4_DQ_KERNEL({name}, {octype})");
            Ok((name, inst))
        } else {
            let name = format!("w8a16_nvfp8_dq_{osfx}");
            let inst = format!("W8A16_NVFP8_DQ_KERNEL({name}, {octype})");
            Ok((name, inst))
        }
    })?;
    let lc = LaunchConfig {
        grid_dim: (grid_1d(total_work, 256), 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let (k_i, n_i) = (k as i32, nrows as i32);
    let stream = dev.cuda_stream();
    let (base_p, _g_w) = data.device_ptr(&stream);
    let q_p = if is_fp4 {
        base_p + (row0 * (k / 2)) as u64
    } else {
        base_p + (row0 * k) as u64
    };
    let bs_p = base_p + (bscale_off + row0 * (k / 16)) as u64;
    let rs_p = base_p + (rscale_off + row0 * 4) as u64;
    let mut b = stream.launch_builder(&f);
    if is_fp4 {
        b.arg(&q_p).arg(&bs_p).arg(&rs_p);
    } else {
        b.arg(&q_p).arg(&rs_p);
    }
    b.arg(&out_ptr).arg(&k_i).arg(&n_i);
    unsafe { b.launch(lc) }.w()?;
    Ok(())
}

/// Planar NVFP4 / NVFP8 exact row-range dequantization (`row0..row0 + nrows`) on CUDA via
/// `kernels/w8a16_impl.h`.
#[allow(clippy::too_many_arguments)]
pub fn nvfp_dq_rows(
    dev: &CudaDevice,
    data: &CudaSlice<u8>,
    bscale_off: usize,
    rscale_off: usize,
    is_fp4: bool,
    k: usize,
    row0: usize,
    nrows: usize,
    out_dtype: DType,
) -> Result<CudaStorage> {
    use cudarc::driver::DevicePtrMut;
    let stream = dev.cuda_stream();
    macro_rules! launch {
        ($t:ty) => {{
            let mut out = unsafe { dev.alloc::<$t>((nrows * k).max(1))? };
            if nrows > 0 && k > 0 {
                let (out_ptr, _go) = out.device_ptr_mut(&stream);
                nvfp_dq_rows_into_ptr(
                    dev,
                    data,
                    bscale_off,
                    rscale_off,
                    is_fp4,
                    k,
                    row0,
                    nrows,
                    out_dtype,
                    out_ptr,
                )?;
            }
            Ok(CudaStorage::wrap_cuda_slice(out, dev.clone()))
        }};
    }
    match out_dtype {
        DType::F32 => launch!(f32),
        DType::F16 => launch!(half::f16),
        DType::BF16 => launch!(half::bf16),
        d => bail!("w8a16 nvfp_dq: unsupported dtype {d:?}"),
    }
}

/// Planar NVFP4 / NVFP8 exact dequantization on CUDA via `kernels/w8a16_impl.h`.
#[allow(clippy::too_many_arguments)]
pub fn nvfp_dq(
    dev: &CudaDevice,
    data: &CudaSlice<u8>,
    bscale_off: usize,
    rscale_off: usize,
    is_fp4: bool,
    k: usize,
    n: usize,
    out_dtype: DType,
) -> Result<CudaStorage> {
    nvfp_dq_rows(dev, data, bscale_off, rscale_off, is_fp4, k, 0, n, out_dtype)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instantiations_parse() {
        // Every instantiation macro is spelled as the Rust side emits it.
        for m in [
            "W8A16_MV_KERNEL(",
            "W8A16_DQ_KERNEL(",
            "W8A16_CVT_KERNEL(",
            "W8A16_CVT2D_KERNEL(",
            "W8A16_MOE_KERNEL(",
            "W8A16_LM_QUANT_KERNEL(",
            "W8A16_NVFP4_MV_KERNEL(",
            "W8A16_NVFP4_DQ_KERNEL(",
            "W8A16_NVFP8_MV_KERNEL(",
            "W8A16_NVFP8_DQ_KERNEL(",
            "W8A16_TILE16_KERNEL(",
            "W8A16_GATE_UP_SILU_KERNEL(",
        ] {
            assert!(SOURCE.contains(&format!("#define {m}")), "{m}");
        }
        for t in [
            GgmlDType::Q8_0,
            GgmlDType::Q4_0,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
        ] {
            let d = decoder(t).unwrap();
            assert_eq!(d.qk, t.block_size());
            assert!(SOURCE.contains(&format!("struct {} {{", d.ty)));
            assert!(SOURCE.contains(&format!("BYTES = {},", t.type_size())));
        }
    }
}
