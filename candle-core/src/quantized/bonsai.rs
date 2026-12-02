//! Ternary Bonsai (`Q2_0_G128`: symmetric `{-1, 0, +1}` 32 B + lossless `FP16` scale 2 B = 34 B per 128 weights)
//! and signed Block-128 Fast Walsh-Hadamard Transform (`H(s ⊙ x)`) across CPU, CUDA (NVRTC), ROCm (HIP), and Vulkan (GLSL).
//!
//! Binary block layout per 128 weights (`BONSAI_BLOCK_BYTES = 34`):
//! - `bytes[0..2]`: IEEE-754 binary16 scale `d` (little-endian)
//! - `bytes[2..34]`: 32 bytes packing 128 2-bit codes (4 per byte, LSB-first):
//!   - `0b00 (0)` -> `0`
//!   - `0b01 (1)` -> `+1`
//!   - `0b10 (2)` -> `-1`
//!   - `0b11 (3)` -> `0`

use rayon::prelude::*;

use super::nvfp::{NvfpFormat, NvfpWeight};
use crate::accel::formats::f32_to_e4m3;
use crate::{bail, DType, Device, Result, Tensor};

pub const BONSAI_BLOCK_ELEMS: usize = 128;
pub const BONSAI_BLOCK_BYTES: usize = 34;
/// `1 / sqrt(128)` for orthonormal 128-point Walsh-Hadamard transform (`H = H^T = H^{-1}`).
pub const BONSAI_INV_SQRT_128: f32 = 0.088_388_35;

/// Decodes IEEE-754 binary16 bits to `f32` (bitwise).
#[inline(always)]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let shift = frac.leading_zeros() - 21;
            let m = (frac << shift) & 0x03FF;
            let e = 127 - 14 - shift;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13) | if frac != 0 { 0x0040_0000 } else { 0 }
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Encodes `f32` to nearest IEEE-754 binary16 bits (round-to-nearest-even).
#[inline(always)]
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7FFF_FFFF;
    if abs >= 0x7F80_0000 {
        return sign | 0x7C00 | if abs > 0x7F80_0000 { 0x0200 } else { 0 };
    }
    if abs > 0x477F_E000 {
        return sign | 0x7C00;
    }
    if abs < 0x3880_0000 {
        if abs < 0x3300_0000 {
            return sign;
        }
        let exp = (abs >> 23) as i32;
        let mant = 0x0080_0000 | (abs & 0x007F_FFFF);
        let shift = (126 - exp) as u32;
        if shift >= 25 {
            return sign;
        }
        let sticky_mask = (1u32 << shift) - 1;
        let q = mant >> shift;
        let rem = mant & sticky_mask;
        let half = 1u32 << (shift - 1);
        let round = if rem > half || (rem == half && (q & 1) != 0) {
            1
        } else {
            0
        };
        return sign | ((q + round) as u16);
    }
    let rebiased = abs - ((127 - 15) << 23);
    let q = rebiased >> 13;
    let rem = rebiased & 0x1FFF;
    let round = if rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0) {
        1
    } else {
        0
    };
    sign | ((q + round) as u16)
}

/// Decodes a 2-bit ternary code (`0 -> 0`, `1 -> +1`, `2 -> -1`, `3 -> 0`).
#[inline(always)]
pub fn decode_code(bits2: u8) -> i8 {
    (bits2 & 1) as i8 - ((bits2 >> 1) & 1) as i8
}

#[inline(always)]
fn fwht_128_signed_block(x: &[f32], sign_byte_slice: &[u8], out: &mut [f32]) {
    for b in 0..16 {
        let sb = sign_byte_slice[b];
        let base = b * 8;
        for bit in 0..8 {
            let v = x[base + bit];
            out[base + bit] = if ((sb >> bit) & 1) != 0 { -v } else { v };
        }
    }
    let mut h = 1usize;
    while h < BONSAI_BLOCK_ELEMS {
        let step = h * 2;
        for start in (0..BONSAI_BLOCK_ELEMS).step_by(step) {
            for j in start..start + h {
                let a = out[j];
                let b = out[j + h];
                out[j] = a + b;
                out[j + h] = a - b;
            }
        }
        h = step;
    }
    for v in out.iter_mut() {
        *v *= BONSAI_INV_SQRT_128;
    }
}

/// Applies signed Block-128 orthonormal Walsh-Hadamard transform `out = H(s ⊙ x)` to `[M, K]`.
pub fn fwht_128_signed_cpu(x: &[f32], sign_bits: &[u8], m: usize, k: usize, out: &mut [f32]) {
    assert!(
        k > 0 && k.is_multiple_of(BONSAI_BLOCK_ELEMS),
        "k={k} must be a multiple of 128"
    );
    assert_eq!(sign_bits.len(), k / 8);
    assert_eq!(x.len(), m * k);
    assert_eq!(out.len(), m * k);

    let sign_block_bytes = BONSAI_BLOCK_ELEMS / 8;
    let process_row = |(xr, or): (&[f32], &mut [f32])| {
        for (blk_x, (sb, blk_o)) in xr.chunks_exact(BONSAI_BLOCK_ELEMS).zip(
            sign_bits
                .chunks_exact(sign_block_bytes)
                .zip(or.chunks_exact_mut(BONSAI_BLOCK_ELEMS)),
        ) {
            fwht_128_signed_block(blk_x, sb, blk_o);
        }
    };

    if m >= 8 {
        x.par_chunks_exact(k)
            .zip(out.par_chunks_exact_mut(k))
            .for_each(process_row);
    } else {
        x.chunks_exact(k)
            .zip(out.chunks_exact_mut(k))
            .for_each(process_row);
    }
}

/// Exact globally L2-optimal symmetric ternary encoding per 128-element group into 34-byte `Q2_0_G128` blocks.
pub fn encode_q2_0_g128_row_exact(w_rot: &[f32], k: usize, out_blocks: &mut [u8]) {
    assert!(k > 0 && k.is_multiple_of(BONSAI_BLOCK_ELEMS));
    assert_eq!(w_rot.len(), k);
    let nb = k / BONSAI_BLOCK_ELEMS;
    assert_eq!(out_blocks.len(), nb * BONSAI_BLOCK_BYTES);

    let mut pairs = [(0.0f32, 0usize); BONSAI_BLOCK_ELEMS];
    let mut codes = [0u8; BONSAI_BLOCK_ELEMS];
    for (g, blk_out) in out_blocks.chunks_exact_mut(BONSAI_BLOCK_BYTES).enumerate() {
        let blk = &w_rot[g * BONSAI_BLOCK_ELEMS..(g + 1) * BONSAI_BLOCK_ELEMS];
        for (i, &val) in blk.iter().enumerate() {
            pairs[i] = (val.abs(), i);
        }
        pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

        let mut best_obj = 0.0f64;
        let mut best_k = 0usize;
        let mut best_sum = 0.0f64;
        let mut sum = 0.0f64;
        for (idx, &(av, _)) in pairs.iter().enumerate() {
            sum += av as f64;
            let cnt = (idx + 1) as f64;
            let obj = (sum * sum) / cnt;
            if obj > best_obj {
                best_obj = obj;
                best_k = idx + 1;
                best_sum = sum;
            }
        }

        if best_k == 0 || best_obj <= 0.0 {
            blk_out.fill(0);
            continue;
        }

        let d_raw = (best_sum / best_k as f64) as f32;
        let d_bits = f32_to_f16_bits(d_raw);
        let d = f16_bits_to_f32(d_bits);
        let thresh = 0.5f32 * d;

        for (i, &val) in blk.iter().enumerate() {
            codes[i] = if val > thresh {
                1
            } else if val < -thresh {
                2
            } else {
                0
            };
        }

        blk_out[0..2].copy_from_slice(&d_bits.to_le_bytes());
        for (bi, quad) in codes.chunks_exact(4).enumerate() {
            blk_out[2 + bi] = quad[0] | (quad[1] << 2) | (quad[2] << 4) | (quad[3] << 6);
        }
    }
}

/// Dequantizes one `Q2_0_G128`-encoded row `[k/128 * 34]` into `out [k]`.
pub fn dequant_q2_0_g128_row(blocks: &[u8], k: usize, out: &mut [f32]) {
    assert!(k > 0 && k.is_multiple_of(BONSAI_BLOCK_ELEMS));
    let nb = k / BONSAI_BLOCK_ELEMS;
    assert_eq!(blocks.len(), nb * BONSAI_BLOCK_BYTES);
    assert_eq!(out.len(), k);

    for (blk_in, blk_out) in blocks
        .chunks_exact(BONSAI_BLOCK_BYTES)
        .zip(out.chunks_exact_mut(BONSAI_BLOCK_ELEMS))
    {
        let d = f16_bits_to_f32(u16::from_le_bytes([blk_in[0], blk_in[1]]));
        for (bi, &byte) in blk_in[2..34].iter().enumerate() {
            let base = bi * 4;
            blk_out[base] = (decode_code(byte & 3) as f32) * d;
            blk_out[base + 1] = (decode_code((byte >> 2) & 3) as f32) * d;
            blk_out[base + 2] = (decode_code((byte >> 4) & 3) as f32) * d;
            blk_out[base + 3] = (decode_code((byte >> 6) & 3) as f32) * d;
        }
    }
}

/// Exact scalar zero-multiply reference `out[M, N] = x_rot[M, K] · Q2(W_rot)^T`.
pub fn q2_0_g128_matmul_scalar(
    x_rot: &[f32],
    blocks: &[u8],
    m: usize,
    n: usize,
    k: usize,
    out: &mut [f32],
) {
    assert!(k > 0 && k.is_multiple_of(BONSAI_BLOCK_ELEMS));
    let row_bytes = (k / BONSAI_BLOCK_ELEMS) * BONSAI_BLOCK_BYTES;
    assert_eq!(x_rot.len(), m * k);
    assert_eq!(blocks.len(), n * row_bytes);
    assert_eq!(out.len(), m * n);

    for r in 0..m {
        let xr = &x_rot[r * k..(r + 1) * k];
        let or = &mut out[r * n..(r + 1) * n];
        for (c, dst) in or.iter_mut().enumerate() {
            let wrow = &blocks[c * row_bytes..(c + 1) * row_bytes];
            let mut acc = 0.0f32;
            for (g, blk) in wrow.chunks_exact(BONSAI_BLOCK_BYTES).enumerate() {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let xg = &xr[g * BONSAI_BLOCK_ELEMS..(g + 1) * BONSAI_BLOCK_ELEMS];
                let mut sum = 0.0f32;
                for (bi, &byte) in blk[2..34].iter().enumerate() {
                    let b = bi * 4;
                    let c0 = byte & 3;
                    let c1 = (byte >> 2) & 3;
                    let c2 = (byte >> 4) & 3;
                    let c3 = (byte >> 6) & 3;
                    if c0 == 1 {
                        sum += xg[b];
                    } else if c0 == 2 {
                        sum -= xg[b];
                    }
                    if c1 == 1 {
                        sum += xg[b + 1];
                    } else if c1 == 2 {
                        sum -= xg[b + 1];
                    }
                    if c2 == 1 {
                        sum += xg[b + 2];
                    } else if c2 == 2 {
                        sum -= xg[b + 2];
                    }
                    if c3 == 1 {
                        sum += xg[b + 3];
                    } else if c3 == 2 {
                        sum -= xg[b + 3];
                    }
                }
                acc = d.mul_add(sum, acc);
            }
            *dst = acc;
        }
    }
}

#[inline(always)]
fn dot_q2_row_branchless(xr: &[f32], wrow: &[u8]) -> f32 {
    let mut acc = 0.0f32;
    for (blk, xg) in wrow
        .chunks_exact(BONSAI_BLOCK_BYTES)
        .zip(xr.chunks_exact(BONSAI_BLOCK_ELEMS))
    {
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        for (bi, &byte) in blk[2..34].iter().enumerate() {
            let b = bi * 4;
            s0 += match byte & 3 {
                1 => xg[b],
                2 => -xg[b],
                _ => 0.0,
            };
            s1 += match (byte >> 2) & 3 {
                1 => xg[b + 1],
                2 => -xg[b + 1],
                _ => 0.0,
            };
            s2 += match (byte >> 4) & 3 {
                1 => xg[b + 2],
                2 => -xg[b + 2],
                _ => 0.0,
            };
            s3 += match (byte >> 6) & 3 {
                1 => xg[b + 3],
                2 => -xg[b + 3],
                _ => 0.0,
            };
        }
        acc = d.mul_add(s0 + s1 + s2 + s3, acc);
    }
    acc
}

/// Zero-multiply parallel CPU `Q2_0_G128` matrix multiplication `out[M, N] = x_rot[M, K] · Q2(W_rot)^T`.
pub fn q2_0_g128_matmul_cpu(
    x_rot: &[f32],
    blocks: &[u8],
    m: usize,
    n: usize,
    k: usize,
    out: &mut [f32],
) {
    assert!(k > 0 && k.is_multiple_of(BONSAI_BLOCK_ELEMS));
    let row_bytes = (k / BONSAI_BLOCK_ELEMS) * BONSAI_BLOCK_BYTES;
    assert_eq!(x_rot.len(), m * k);
    assert_eq!(blocks.len(), n * row_bytes);
    assert_eq!(out.len(), m * n);
    if m == 0 || n == 0 {
        return;
    }

    if m == 1 {
        let xr = &x_rot[..k];
        if n >= 128 {
            out.par_chunks_mut(64).enumerate().for_each(|(ci, chunk)| {
                let c0 = ci * 64;
                for (j, dst) in chunk.iter_mut().enumerate() {
                    let wrow = &blocks[(c0 + j) * row_bytes..(c0 + j + 1) * row_bytes];
                    *dst = dot_q2_row_branchless(xr, wrow);
                }
            });
        } else {
            for (c, dst) in out.iter_mut().enumerate() {
                let wrow = &blocks[c * row_bytes..(c + 1) * row_bytes];
                *dst = dot_q2_row_branchless(xr, wrow);
            }
        }
        return;
    }

    x_rot
        .par_chunks_exact(k)
        .zip(out.par_chunks_exact_mut(n))
        .for_each(|(xr, or)| {
            for (c, dst) in or.iter_mut().enumerate() {
                let wrow = &blocks[c * row_bytes..(c + 1) * row_bytes];
                *dst = dot_q2_row_branchless(xr, wrow);
            }
        });
}

/// Device-resident Ternary Bonsai (`Q2_0_G128` + signed Block-128 Hadamard) weight `[N, K]`.
///
/// Dispatches across CUDA (NVRTC `bonsai_impl.h`), ROCm (`Module::Bonsai`), Vulkan (GLSL shaders),
/// and CPU/Metal parallel reference kernels.
#[derive(Debug, Clone)]
pub struct BonsaiQ2Weight {
    n: usize,
    k: usize,
    /// `U8` tensor `[n, (k / 128) * 34]` on target device.
    blocks: Tensor,
    /// `U8` tensor `[k / 8]` on target device.
    sign: Tensor,
}

impl BonsaiQ2Weight {
    /// Creates a [`BonsaiQ2Weight`] on `device` from raw byte slices.
    pub fn from_raw(
        blocks: &[u8],
        sign: &[u8],
        n: usize,
        k: usize,
        device: &Device,
    ) -> Result<Self> {
        if k == 0 || !k.is_multiple_of(BONSAI_BLOCK_ELEMS) {
            bail!("BonsaiQ2Weight: k={k} must be a positive multiple of {BONSAI_BLOCK_ELEMS}");
        }
        let nb = k / BONSAI_BLOCK_ELEMS;
        let row_bytes = nb * BONSAI_BLOCK_BYTES;
        if blocks.len() != n * row_bytes {
            bail!(
                "BonsaiQ2Weight: blocks length {} != expected {}",
                blocks.len(),
                n * row_bytes
            );
        }
        if sign.len() != k / 8 {
            bail!(
                "BonsaiQ2Weight: sign length {} != expected {}",
                sign.len(),
                k / 8
            );
        }
        let blocks_t = Tensor::from_slice(blocks, (n, row_bytes), device)?;
        let sign_t = Tensor::from_slice(sign, k / 8, device)?;
        Ok(Self {
            n,
            k,
            blocks: blocks_t,
            sign: sign_t,
        })
    }

    /// Wraps existing device `U8` tensors `blocks [n, (k / 128) * 34]` and `sign [k / 8]`.
    pub fn from_tensors(blocks: Tensor, sign: Tensor, n: usize, k: usize) -> Result<Self> {
        if k == 0 || !k.is_multiple_of(BONSAI_BLOCK_ELEMS) {
            bail!("BonsaiQ2Weight: k={k} must be a positive multiple of {BONSAI_BLOCK_ELEMS}");
        }
        let row_bytes = (k / BONSAI_BLOCK_ELEMS) * BONSAI_BLOCK_BYTES;
        if blocks.dtype() != DType::U8 || blocks.dims() != [n, row_bytes] {
            bail!(
                "BonsaiQ2Weight: blocks shape/dtype {:?} {:?} != expected U8 [{n}, {row_bytes}]",
                blocks.dtype(),
                blocks.dims()
            );
        }
        if sign.dtype() != DType::U8 || sign.dims() != [k / 8] {
            bail!(
                "BonsaiQ2Weight: sign shape/dtype {:?} {:?} != expected U8 [{}]",
                sign.dtype(),
                sign.dims(),
                k / 8
            );
        }
        Ok(Self { n, k, blocks, sign })
    }

    pub fn dims(&self) -> (usize, usize) {
        (self.n, self.k)
    }

    pub fn blocks(&self) -> &Tensor {
        &self.blocks
    }

    pub fn sign(&self) -> &Tensor {
        &self.sign
    }

    pub fn device(&self) -> &Device {
        self.blocks.device()
    }

    /// Computes fused dual-projection SwiGLU `y = silu(x @ gate^T) * (x @ up^T)` for matching
    /// shapes and shared Hadamard sign pattern on `x` (`M <= 8` on CUDA/ROCm uses single FWHT +
    /// single-pass kernel; otherwise falls back cleanly).
    pub fn forward_pair_silu(gate: &Self, up: &Self, x: &Tensor) -> Result<Tensor> {
        if gate.n != up.n || gate.k != up.k {
            bail!(
                "BonsaiQ2Weight::forward_pair_silu: shape mismatch ({}, {}) != ({}, {})",
                gate.n,
                gate.k,
                up.n,
                up.k
            );
        }
        let x_dims = x.dims();
        let Some(&last) = x_dims.last() else {
            bail!("BonsaiQ2Weight::forward_pair_silu: rank-0 input");
        };
        if last != gate.k {
            bail!(
                "BonsaiQ2Weight::forward_pair_silu: input dim {last} != K {}",
                gate.k
            );
        }
        let mut out_dims = x_dims.to_vec();
        *out_dims.last_mut().unwrap() = gate.n;
        let orig_dt = x.dtype();
        let flat = x.reshape(((), gate.k))?;
        let m = flat.dim(0)?;
        if m == 0 {
            return Tensor::zeros(out_dims, orig_dt, x.device());
        }
        if m <= 8 && gate.sign.device().same_device(up.sign.device()) {
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            {
                let signs_equal = (gate.sign.id() == up.sign.id())
                    || gate
                        .sign
                        .to_device(&Device::Cpu)?
                        .to_vec1::<u8>()?
                        == up.sign.to_device(&Device::Cpu)?.to_vec1::<u8>()?;
                if signs_equal {
                    let x_f32 = if flat.dtype() == DType::F32 && flat.is_contiguous() {
                        flat
                    } else {
                        flat.to_dtype(DType::F32)?.force_contiguous()?
                    };
                    #[cfg(feature = "cuda")]
                    if let Device::Cuda(dev) = gate.blocks.device() {
                        if let Some(y_f32) = cuda_impl::forward_pair_silu_f32(
                            dev,
                            &x_f32,
                            &gate.blocks,
                            &up.blocks,
                            &gate.sign,
                            m,
                            gate.n,
                            gate.k,
                        )? {
                            let y = if orig_dt == DType::F32 {
                                y_f32
                            } else {
                                y_f32.to_dtype(orig_dt)?
                            };
                            return y.reshape(out_dims);
                        }
                    }
                    #[cfg(feature = "rocm")]
                    if let Device::Rocm(dev) = gate.blocks.device() {
                        if let Some(y_f32) = rocm_impl::forward_pair_silu_f32(
                            dev,
                            &x_f32,
                            &gate.blocks,
                            &up.blocks,
                            &gate.sign,
                            m,
                            gate.n,
                            gate.k,
                        )? {
                            let y = if orig_dt == DType::F32 {
                                y_f32
                            } else {
                                y_f32.to_dtype(orig_dt)?
                            };
                            return y.reshape(out_dims);
                        }
                    }
                }
            }
        }
        let g = gate.forward(x)?;
        let u = up.forward(x)?;
        crate::decoder_ops::silu_mul(&g, &u)
    }

    pub fn storage_size_in_bytes(&self) -> usize {
        self.blocks.elem_count() + self.sign.elem_count()
    }

    /// Computes `y = x · (Q2(W_rot) · H(s ⊙ ·))^T` preserving `x`'s dtype and leading dimensions.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut out_dims = x.dims().to_vec();
        let Some(last) = out_dims.last_mut() else {
            bail!("BonsaiQ2Weight::forward: rank-0 input")
        };
        if *last != self.k {
            bail!("BonsaiQ2Weight::forward: input dim {} != K {}", *last, self.k);
        }
        *last = self.n;
        let orig_dt = x.dtype();
        let flat = x.reshape(((), self.k))?;
        let m = flat.dim(0)?;
        if m == 0 {
            return Tensor::zeros(out_dims, orig_dt, x.device());
        }
        let x_f32 = if flat.dtype() == DType::F32 && flat.is_contiguous() {
            flat
        } else {
            flat.to_dtype(DType::F32)?.force_contiguous()?
        };

        let y_f32 = self.forward_f32_2d(&x_f32, m)?;
        let y = if orig_dt == DType::F32 {
            y_f32
        } else {
            y_f32.to_dtype(orig_dt)?
        };
        y.reshape(out_dims)
    }

    fn forward_f32_2d(&self, x_f32: &Tensor, m: usize) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if let Device::Cuda(dev) = self.blocks.device() {
            if let Some(y) = cuda_impl::forward_f32(dev, x_f32, &self.blocks, &self.sign, m, self.n, self.k)? {
                return Ok(y);
            }
        }

        #[cfg(feature = "rocm")]
        if let Device::Rocm(dev) = self.blocks.device() {
            if let Some(y) = rocm_impl::forward_f32(dev, x_f32, &self.blocks, &self.sign, m, self.n, self.k)? {
                return Ok(y);
            }
        }

        #[cfg(feature = "vulkan")]
        if let Device::Vulkan(dev) = self.blocks.device() {
            if crate::vulkan_backend::decoder_ops::vk_fused_ready(dev) {
                let (xs, xl) = x_f32.storage_and_layout();
                let (bs, _) = self.blocks.storage_and_layout();
                let (ss, _) = self.sign.storage_and_layout();
                if let (
                    crate::Storage::Vulkan(vx),
                    crate::Storage::Vulkan(vb),
                    crate::Storage::Vulkan(vs),
                ) = (&*xs, &*bs, &*ss)
                {
                    let x_rot = crate::vulkan_backend::bonsai::fwht128_signed_f32(
                        dev,
                        vx,
                        xl.start_offset(),
                        vs,
                        m,
                        self.k,
                    )?;
                    let out = crate::vulkan_backend::bonsai::q2_0_g128_matmul_f32(
                        dev,
                        &x_rot,
                        vb,
                        m,
                        self.n,
                        self.k,
                    )?;
                    return Ok(crate::tensor::from_storage(
                        crate::Storage::Vulkan(out),
                        (m, self.n),
                        crate::op::BackpropOp::none(),
                        false,
                    ));
                }
            }
        }

        // Portable parallel CPU fallback (or Metal/host fallback).
        let x_vec = x_f32.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        let blocks = self.blocks.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<u8>()?;
        let sign = self.sign.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<u8>()?;
        let mut x_rot = vec![0.0f32; m * self.k];
        fwht_128_signed_cpu(&x_vec, &sign, m, self.k, &mut x_rot);
        let mut out = vec![0.0f32; m * self.n];
        q2_0_g128_matmul_cpu(&x_rot, &blocks, m, self.n, self.k, &mut out);
        Tensor::from_vec(out, (m, self.n), self.blocks.device())
    }

    /// Dequantizes the rotated `Q2_0_G128` matrix (`[N, K]`, F32) in rotated domain.
    pub fn dequantize_rotated(&self) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if let Device::Cuda(dev) = self.blocks.device() {
            return cuda_impl::dequant_rotated(dev, &self.blocks, self.n, self.k);
        }
        #[cfg(feature = "rocm")]
        if let Device::Rocm(dev) = self.blocks.device() {
            if let Some(t) = rocm_impl::dequant_rotated(dev, &self.blocks, self.n, self.k)? {
                return Ok(t);
            }
        }
        let blocks = self.blocks.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<u8>()?;
        let row_bytes = (self.k / BONSAI_BLOCK_ELEMS) * BONSAI_BLOCK_BYTES;
        let mut out = vec![0.0f32; self.n * self.k];
        for r in 0..self.n {
            dequant_q2_0_g128_row(
                &blocks[r * row_bytes..(r + 1) * row_bytes],
                self.k,
                &mut out[r * self.k..(r + 1) * self.k],
            );
        }
        Tensor::from_vec(out, (self.n, self.k), self.blocks.device())
    }

    /// Promotes ternary codes `{-1, 0, +1}` into NVFP4 (`E2M1`: `0xA` = `-1.0`, `0x0` = `0.0`, `0x2` = `+1.0`)
    /// with per-16-elem `E4M3FN` scales representing each 128-group FP16 scale `d` cleanly (register/prefill parity).
    pub fn to_nvfp4(&self) -> Result<NvfpWeight> {
        let blocks = self.blocks.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<u8>()?;
        let nb_128 = self.k / BONSAI_BLOCK_ELEMS;
        let row_bytes = nb_128 * BONSAI_BLOCK_BYTES;
        let nb_16 = self.k / 16;
        let mut qdata = Vec::with_capacity(self.n * (self.k / 2));
        let mut bscale = Vec::with_capacity(self.n * nb_16);
        let mut rscale = Vec::with_capacity(self.n);

        for r in 0..self.n {
            let row = &blocks[r * row_bytes..(r + 1) * row_bytes];
            let mut max_d = 0.0f32;
            for g in 0..nb_128 {
                let blk = &row[g * BONSAI_BLOCK_BYTES..(g + 1) * BONSAI_BLOCK_BYTES];
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]])).abs();
                max_d = max_d.max(d);
            }
            let gscale = if max_d > 0.0 { max_d / 448.0 } else { 1.0 };
            rscale.push(gscale);
            for g in 0..nb_128 {
                let blk = &row[g * BONSAI_BLOCK_BYTES..(g + 1) * BONSAI_BLOCK_BYTES];
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let sb = f32_to_e4m3(d / gscale);
                for _ in 0..8 {
                    bscale.push(sb);
                }
                for pair_byte in &blk[2..34] {
                    // 4 ternary codes per byte -> 2 output bytes (2 nibbles each)
                    let codes = [
                        pair_byte & 3,
                        (pair_byte >> 2) & 3,
                        (pair_byte >> 4) & 3,
                        (pair_byte >> 6) & 3,
                    ];
                    let to_e2m1 = |c: u8| -> u8 {
                        match c {
                            1 => 0x2, // +1.0 in E2M1
                            2 => 0xA, // -1.0 in E2M1
                            _ => 0x0, //  0.0 in E2M1
                        }
                    };
                    qdata.push(to_e2m1(codes[0]) | (to_e2m1(codes[1]) << 4));
                    qdata.push(to_e2m1(codes[2]) | (to_e2m1(codes[3]) << 4));
                }
            }
        }
        NvfpWeight::from_safetensors_parts(
            &qdata,
            Some(&bscale),
            &rscale,
            self.n,
            self.k,
            NvfpFormat::Nvfp4,
            self.device(),
        )
    }
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use crate::cuda_backend::{CudaDevice, CudaStorage, WrapErr};
    use crate::quantized::w8a16;
    use crate::{bail, Result, Tensor};
    use cudarc::driver::{CudaFunction, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};

    const BONSAI_SRC: &str = include_str!("../../kernels/bonsai_impl.h");

    fn get_func(dev: &CudaDevice, tag: u64, name: &str, inst: &str) -> Result<CudaFunction> {
        dev.get_or_compile_w8a16_func(tag, || {
            let clean = crate::accel::sources::strip_includes(BONSAI_SRC);
            Ok((
                name.to_string(),
                format!("candle_{name}"),
                format!("{clean}\n{inst}\n"),
            ))
        })
    }

    pub fn forward_f32(
        dev: &CudaDevice,
        x_f32: &Tensor,
        blocks: &Tensor,
        sign: &Tensor,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Option<Tensor>> {
        let (xs, xl) = x_f32.storage_and_layout();
        let (bs, _) = blocks.storage_and_layout();
        let (ss, _) = sign.storage_and_layout();
        let (crate::Storage::Cuda(xc), crate::Storage::Cuda(bc), crate::Storage::Cuda(sc)) =
            (&*xs, &*bs, &*ss)
        else {
            bail!("Bonsai CUDA: tensors are not on CUDA device");
        };
        let x_slice = xc.as_cuda_slice::<f32>()?;
        let b_slice = bc.as_cuda_slice::<u8>()?;
        let s_slice = sc.as_cuda_slice::<u8>()?;

        let f_fwht = get_func(
            dev,
            11,
            "bonsai_fwht128_signed_f32",
            "BONSAI_FWHT128_KERNEL(bonsai_fwht128_signed_f32)",
        )?;
        let stream = dev.cuda_stream();
        let x_view = x_slice.slice(xl.start_offset()..xl.start_offset() + m * k);
        let (x_ptr, _gx) = x_view.device_ptr(&stream);
        let (b_ptr, _gb) = b_slice.device_ptr(&stream);
        let (s_ptr, _gs) = s_slice.device_ptr(&stream);
        let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);
        let lc_fwht = LaunchConfig {
            grid_dim: ((k / 128) as u32, m as u32, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        };

        // Fast Tier-1 (M <= 8) and Tier-2 (8 < M <= 64): reuse `bonsai_x_rot` workspace and
        // execute on-chip F32 matmul/tile16 without allocating x_rot, y dead buffers, or BF16 tiles.
        if m <= w8a16::TILE16_MAX_ROWS {
            let mut y = unsafe { dev.alloc::<f32>(m * n)? };
            {
                let (y_ptr, _gy) = y.device_ptr_mut(&stream);
                let mut ws = dev.workspaces();
                let x_rot_ptr = ws.ensure(dev, "bonsai_x_rot", m * k * 4)?;
                {
                    let mut b = stream.launch_builder(&f_fwht);
                    b.arg(&x_ptr)
                        .arg(&s_ptr)
                        .arg(&x_rot_ptr)
                        .arg(&m_i)
                        .arg(&k_i);
                    unsafe { b.launch(lc_fwht) }.w()?;
                }
                if m <= 8 {
                    let f_mm = get_func(
                        dev,
                        12,
                        "bonsai_q2_0_g128_matmul_f32",
                        "BONSAI_Q2_MATMUL_KERNEL(bonsai_q2_0_g128_matmul_f32)",
                    )?;
                    let lc_mm = LaunchConfig {
                        grid_dim: (n.div_ceil(4) as u32, m.div_ceil(4) as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut b = stream.launch_builder(&f_mm);
                    b.arg(&x_rot_ptr)
                        .arg(&b_ptr)
                        .arg(&y_ptr)
                        .arg(&m_i)
                        .arg(&n_i)
                        .arg(&k_i);
                    unsafe { b.launch(lc_mm) }.w()?;
                } else {
                    let f_t16 = get_func(
                        dev,
                        16,
                        "bonsai_q2_0_g128_tile16_f32",
                        "BONSAI_Q2_TILE16_KERNEL(bonsai_q2_0_g128_tile16_f32)",
                    )?;
                    let lc_t16 = LaunchConfig {
                        grid_dim: (n.div_ceil(4) as u32, m.div_ceil(16) as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut b = stream.launch_builder(&f_t16);
                    b.arg(&x_rot_ptr)
                        .arg(&b_ptr)
                        .arg(&y_ptr)
                        .arg(&m_i)
                        .arg(&n_i)
                        .arg(&k_i);
                    unsafe { b.launch(lc_t16) }.w()?;
                }
            }
            let st = CudaStorage::wrap_cuda_slice(y, dev.clone());
            return Ok(Some(crate::tensor::from_storage(
                crate::Storage::Cuda(st),
                (m, n),
                crate::op::BackpropOp::none(),
                false,
            )));
        }

        // Prefill (M > 64): compute FWHT(x), then Tensor Core tiled GEMM using `"w8a16_dq_tile"`.
        let mut x_rot = unsafe { dev.alloc::<f32>(m * k)? };
        {
            let mut b = stream.launch_builder(&f_fwht);
            b.arg(&x_view)
                .arg(s_slice)
                .arg(&mut x_rot)
                .arg(&m_i)
                .arg(&k_i);
            unsafe { b.launch(lc_fwht) }.w()?;
        }

        let tc_dt = w8a16::tensor_core_gemm_dtype(dev);
        if tc_dt != crate::DType::F32 {
            let x_rot_st = CudaStorage::wrap_cuda_slice(x_rot, dev.clone());
            let x_rot_t = crate::tensor::from_storage(
                crate::Storage::Cuda(x_rot_st),
                (m, k),
                crate::op::BackpropOp::none(),
                false,
            );
            let x_tc = x_rot_t.to_dtype(tc_dt)?;
            drop(x_rot_t);
            let (xtc_st, xtc_l) = x_tc.storage_and_layout();
            let crate::Storage::Cuda(xtc_cs) = &*xtc_st else {
                bail!("Bonsai CUDA: converted tensor not on CUDA");
            };
            let tile_rows = (w8a16::dequant_tile_bytes() / (k * 2).max(1)).clamp(1, n);
            let out_st = w8a16::gemm_tiles_f32_out_ws(
                dev,
                xtc_cs,
                xtc_l.start_offset(),
                m,
                n,
                k,
                tile_rows,
                |row0, nrows, dst_ptr| {
                    dequant_rows_16_into_ptr(dev, b_slice, k, row0, nrows, tc_dt, dst_ptr)
                },
            )?;
            let _ = x_view.device_ptr(&stream);
            return Ok(Some(crate::tensor::from_storage(
                crate::Storage::Cuda(out_st),
                (m, n),
                crate::op::BackpropOp::none(),
                false,
            )));
        }

        let f_mm = get_func(
            dev,
            12,
            "bonsai_q2_0_g128_matmul_f32",
            "BONSAI_Q2_MATMUL_KERNEL(bonsai_q2_0_g128_matmul_f32)",
        )?;
        let mut y = unsafe { dev.alloc::<f32>(m * n)? };
        let lc_mm = LaunchConfig {
            grid_dim: (n.div_ceil(4) as u32, m.div_ceil(4) as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = stream.launch_builder(&f_mm);
        b.arg(&x_rot)
            .arg(b_slice)
            .arg(&mut y)
            .arg(&m_i)
            .arg(&n_i)
            .arg(&k_i);
        unsafe { b.launch(lc_mm) }.w()?;

        let _ = (
            x_view.device_ptr(&stream),
            y.device_ptr_mut(&stream),
        );
        let st = CudaStorage::wrap_cuda_slice(y, dev.clone());
        Ok(Some(crate::tensor::from_storage(
            crate::Storage::Cuda(st),
            (m, n),
            crate::op::BackpropOp::none(),
            false,
        )))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_pair_silu_f32(
        dev: &CudaDevice,
        x_f32: &Tensor,
        blocks_g: &Tensor,
        blocks_u: &Tensor,
        sign: &Tensor,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Option<Tensor>> {
        if m == 0 || m > 8 {
            return Ok(None);
        }
        let (xs, xl) = x_f32.storage_and_layout();
        let (bgs, _) = blocks_g.storage_and_layout();
        let (bus, _) = blocks_u.storage_and_layout();
        let (ss, _) = sign.storage_and_layout();
        let (
            crate::Storage::Cuda(xc),
            crate::Storage::Cuda(bgc),
            crate::Storage::Cuda(buc),
            crate::Storage::Cuda(sc),
        ) = (&*xs, &*bgs, &*bus, &*ss)
        else {
            bail!("Bonsai CUDA: tensors are not on CUDA device");
        };
        let x_slice = xc.as_cuda_slice::<f32>()?;
        let bg_slice = bgc.as_cuda_slice::<u8>()?;
        let bu_slice = buc.as_cuda_slice::<u8>()?;
        let s_slice = sc.as_cuda_slice::<u8>()?;
        let f_fwht = get_func(
            dev,
            11,
            "bonsai_fwht128_signed_f32",
            "BONSAI_FWHT128_KERNEL(bonsai_fwht128_signed_f32)",
        )?;
        let (tag, name, inst) = if m == 1 {
            (
                17u64,
                "bonsai_q2_0_g128_gus1_f32",
                "BONSAI_Q2_GATE_UP_SILU_KERNEL(bonsai_q2_0_g128_gus1_f32, 1)",
            )
        } else {
            (
                18u64,
                "bonsai_q2_0_g128_gus8_f32",
                "BONSAI_Q2_GATE_UP_SILU_KERNEL(bonsai_q2_0_g128_gus8_f32, 8)",
            )
        };
        let f_gus = get_func(dev, tag, name, inst)?;
        let stream = dev.cuda_stream();
        let x_view = x_slice.slice(xl.start_offset()..xl.start_offset() + m * k);
        let (x_ptr, _gx) = x_view.device_ptr(&stream);
        let (bg_ptr, _gbg) = bg_slice.device_ptr(&stream);
        let (bu_ptr, _gbu) = bu_slice.device_ptr(&stream);
        let (s_ptr, _gs) = s_slice.device_ptr(&stream);
        let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);
        let mut y = unsafe { dev.alloc::<f32>(m * n)? };
        {
            let (y_ptr, _gy) = y.device_ptr_mut(&stream);
            let mut ws = dev.workspaces();
            let x_rot_ptr = ws.ensure(dev, "bonsai_x_rot", m * k * 4)?;
            let lc_fwht = LaunchConfig {
                grid_dim: ((k / 128) as u32, m as u32, 1),
                block_dim: (64, 1, 1),
                shared_mem_bytes: 0,
            };
            {
                let mut b = stream.launch_builder(&f_fwht);
                b.arg(&x_ptr)
                    .arg(&s_ptr)
                    .arg(&x_rot_ptr)
                    .arg(&m_i)
                    .arg(&k_i);
                unsafe { b.launch(lc_fwht) }.w()?;
            }
            let lc_gus = LaunchConfig {
                grid_dim: (n.div_ceil(4) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            {
                let mut b = stream.launch_builder(&f_gus);
                b.arg(&x_rot_ptr)
                    .arg(&bg_ptr)
                    .arg(&bu_ptr)
                    .arg(&y_ptr)
                    .arg(&m_i)
                    .arg(&n_i)
                    .arg(&k_i);
                unsafe { b.launch(lc_gus) }.w()?;
            }
        }
        let st = CudaStorage::wrap_cuda_slice(y, dev.clone());
        Ok(Some(crate::tensor::from_storage(
            crate::Storage::Cuda(st),
            (m, n),
            crate::op::BackpropOp::none(),
            false,
        )))
    }

    fn dequant_rows_16_into_ptr(
        dev: &CudaDevice,
        b_slice: &cudarc::driver::CudaSlice<u8>,
        k: usize,
        row0: usize,
        nrows: usize,
        out_dt: crate::DType,
        out_ptr: u64,
    ) -> Result<()> {
        if nrows == 0 || k == 0 {
            return Ok(());
        }
        let (tag, name, inst) = match out_dt {
            crate::DType::BF16 => (
                14u64,
                "bonsai_q2_0_g128_dq_rows_bf16",
                "BONSAI_Q2_DEQUANT_ROWS_16_KERNEL(bonsai_q2_0_g128_dq_rows_bf16, b_f2bf)",
            ),
            crate::DType::F16 => (
                15u64,
                "bonsai_q2_0_g128_dq_rows_f16",
                "BONSAI_Q2_DEQUANT_ROWS_16_KERNEL(bonsai_q2_0_g128_dq_rows_f16, b_f2h)",
            ),
            other => bail!("Bonsai CUDA dequant_rows_16: unsupported dtype {other:?}"),
        };
        let f_dq = get_func(dev, tag, name, inst)?;
        let stream = dev.cuda_stream();
        let total = nrows * (k / 128);
        let (row0_i, nrows_i, k_i) = (row0 as i32, nrows as i32, k as i32);
        // 256 threads = 8 warps of 32 lanes, 1 warp per 128-element block.
        let lc = LaunchConfig {
            grid_dim: (total.div_ceil(8).clamp(1, 65535) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = stream.launch_builder(&f_dq);
        b.arg(b_slice)
            .arg(&out_ptr)
            .arg(&row0_i)
            .arg(&nrows_i)
            .arg(&k_i);
        unsafe { b.launch(lc) }.w()?;
        Ok(())
    }

    pub fn dequant_rotated(
        dev: &CudaDevice,
        blocks: &Tensor,
        n: usize,
        k: usize,
    ) -> Result<Tensor> {
        let (bs, _) = blocks.storage_and_layout();
        let crate::Storage::Cuda(bc) = &*bs else {
            bail!("Bonsai CUDA: blocks not on CUDA device");
        };
        let b_slice = bc.as_cuda_slice::<u8>()?;
        let f_dq = get_func(
            dev,
            13,
            "bonsai_q2_0_g128_dequant_f32",
            "BONSAI_Q2_DEQUANT_KERNEL(bonsai_q2_0_g128_dequant_f32)",
        )?;
        let stream = dev.cuda_stream();
        let mut out = unsafe { dev.alloc::<f32>(n * k)? };
        let (n_i, k_i) = (n as i32, k as i32);
        let total = n * (k / 128);
        // 256 threads = 8 warps of 32 lanes, 1 warp per 128-element block.
        let lc = LaunchConfig {
            grid_dim: (total.div_ceil(8).clamp(1, 65535) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = stream.launch_builder(&f_dq);
        b.arg(b_slice).arg(&mut out).arg(&n_i).arg(&k_i);
        unsafe { b.launch(lc) }.w()?;
        let st = CudaStorage::wrap_cuda_slice(out, dev.clone());
        Ok(crate::tensor::from_storage(
            crate::Storage::Cuda(st),
            (n, k),
            crate::op::BackpropOp::none(),
            false,
        ))
    }
}

#[cfg(feature = "rocm")]
mod rocm_impl {
    use crate::rocm_backend::kernels::Module;
    use crate::rocm_backend::utils::LaunchArgs;
    use crate::rocm_backend::{RocmDevice, RocmStorage};
    use crate::{DType, Result, Tensor};

    pub fn forward_f32(
        dev: &RocmDevice,
        x_f32: &Tensor,
        blocks: &Tensor,
        sign: &Tensor,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Option<Tensor>> {
        let Ok(f_fwht) = dev.get_func(Module::Bonsai, "bonsai_fwht128_signed_f32") else {
            return Ok(None);
        };
        let Ok(f_mm) = dev.get_func(Module::Bonsai, "bonsai_q2_0_g128_matmul_f32") else {
            return Ok(None);
        };
        let (xs, xl) = x_f32.storage_and_layout();
        let (bs, _) = blocks.storage_and_layout();
        let (ss, _) = sign.storage_and_layout();
        let (
            crate::Storage::Rocm(rx),
            crate::Storage::Rocm(rb),
            crate::Storage::Rocm(rs),
        ) = (&*xs, &*bs, &*ss)
        else {
            return Ok(None);
        };

        let x_rot = dev.alloc((m * k).max(1) * 4)?;
        let y = dev.alloc((m * n).max(1) * 4)?;
        let xp = unsafe { rx.device_ptr().add(xl.start_offset() * 4) };
        let bp = rb.device_ptr();
        let sp = rs.device_ptr();

        let mut args_fwht = LaunchArgs::new();
        args_fwht
            .ptr(xp)
            .ptr(sp)
            .ptr(x_rot.as_mut_ptr())
            .u32(m as u32)
            .u32(k as u32);
        dev.launch(
            f_fwht,
            ((k / 128) as u32, m as u32, 1),
            (64, 1, 1),
            0,
            &mut args_fwht,
        )?;

        if m > 8 && m <= 16 {
            if let Ok(f_t16) = dev.get_func(Module::Bonsai, "bonsai_q2_0_g128_tile16_f32") {
                let mut args_t16 = LaunchArgs::new();
                args_t16
                    .ptr(x_rot.as_mut_ptr())
                    .ptr(bp)
                    .ptr(y.as_mut_ptr())
                    .u32(m as u32)
                    .u32(n as u32)
                    .u32(k as u32);
                dev.launch(
                    f_t16,
                    (n.div_ceil(4) as u32, m.div_ceil(16) as u32, 1),
                    (128, 1, 1),
                    0,
                    &mut args_t16,
                )?;
                let out_st = RocmStorage::new(y, DType::F32, dev.clone());
                return Ok(Some(crate::tensor::from_storage(
                    crate::Storage::Rocm(out_st),
                    (m, n),
                    crate::op::BackpropOp::none(),
                    false,
                )));
            }
        }

        let mut args_mm = LaunchArgs::new();
        args_mm
            .ptr(x_rot.as_mut_ptr())
            .ptr(bp)
            .ptr(y.as_mut_ptr())
            .u32(m as u32)
            .u32(n as u32)
            .u32(k as u32);
        dev.launch(
            f_mm,
            (n.div_ceil(4) as u32, m.div_ceil(4) as u32, 1),
            (128, 1, 1),
            0,
            &mut args_mm,
        )?;

        let out_st = RocmStorage::new(y, DType::F32, dev.clone());
        Ok(Some(crate::tensor::from_storage(
            crate::Storage::Rocm(out_st),
            (m, n),
            crate::op::BackpropOp::none(),
            false,
        )))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_pair_silu_f32(
        dev: &RocmDevice,
        x_f32: &Tensor,
        blocks_g: &Tensor,
        blocks_u: &Tensor,
        sign: &Tensor,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Option<Tensor>> {
        if m == 0 || m > 8 {
            return Ok(None);
        }
        let Ok(f_fwht) = dev.get_func(Module::Bonsai, "bonsai_fwht128_signed_f32") else {
            return Ok(None);
        };
        let fname = if m == 1 {
            "bonsai_q2_0_g128_gus1_f32"
        } else {
            "bonsai_q2_0_g128_gus8_f32"
        };
        let Ok(f_gus) = dev.get_func(Module::Bonsai, fname) else {
            return Ok(None);
        };
        let (xs, xl) = x_f32.storage_and_layout();
        let (bgs, _) = blocks_g.storage_and_layout();
        let (bus, _) = blocks_u.storage_and_layout();
        let (ss, _) = sign.storage_and_layout();
        let (
            crate::Storage::Rocm(rx),
            crate::Storage::Rocm(rbg),
            crate::Storage::Rocm(rbu),
            crate::Storage::Rocm(rs),
        ) = (&*xs, &*bgs, &*bus, &*ss)
        else {
            return Ok(None);
        };
        let x_rot = dev.alloc((m * k).max(1) * 4)?;
        let y = dev.alloc((m * n).max(1) * 4)?;
        let xp = unsafe { rx.device_ptr().add(xl.start_offset() * 4) };
        let mut args_fwht = LaunchArgs::new();
        args_fwht
            .ptr(xp)
            .ptr(rs.device_ptr())
            .ptr(x_rot.as_mut_ptr())
            .u32(m as u32)
            .u32(k as u32);
        dev.launch(
            f_fwht,
            ((k / 128) as u32, m as u32, 1),
            (64, 1, 1),
            0,
            &mut args_fwht,
        )?;
        let mut args_gus = LaunchArgs::new();
        args_gus
            .ptr(x_rot.as_mut_ptr())
            .ptr(rbg.device_ptr())
            .ptr(rbu.device_ptr())
            .ptr(y.as_mut_ptr())
            .u32(m as u32)
            .u32(n as u32)
            .u32(k as u32);
        dev.launch(
            f_gus,
            (n.div_ceil(4) as u32, 1, 1),
            (128, 1, 1),
            0,
            &mut args_gus,
        )?;
        let out_st = RocmStorage::new(y, DType::F32, dev.clone());
        Ok(Some(crate::tensor::from_storage(
            crate::Storage::Rocm(out_st),
            (m, n),
            crate::op::BackpropOp::none(),
            false,
        )))
    }

    pub fn dequant_rotated(
        dev: &RocmDevice,
        blocks: &Tensor,
        n: usize,
        k: usize,
    ) -> Result<Option<Tensor>> {
        let Ok(f_dq) = dev.get_func(Module::Bonsai, "bonsai_q2_0_g128_dequant_f32") else {
            return Ok(None);
        };
        let (bs, _) = blocks.storage_and_layout();
        let crate::Storage::Rocm(rb) = &*bs else {
            return Ok(None);
        };
        let out = dev.alloc((n * k).max(1) * 4)?;
        let mut args = LaunchArgs::new();
        args.ptr(rb.device_ptr())
            .ptr(out.as_mut_ptr())
            .u32(n as u32)
            .u32(k as u32);
        let grid = (n * (k / 128)).div_ceil(8).clamp(1, 65535) as u32;
        dev.launch(f_dq, (grid, 1, 1), (256, 1, 1), 0, &mut args)?;
        let out_st = RocmStorage::new(out, DType::F32, dev.clone());
        Ok(Some(crate::tensor::from_storage(
            crate::Storage::Rocm(out_st),
            (n, k),
            crate::op::BackpropOp::none(),
            false,
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.max(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s as f32 / u32::MAX as f32) - 0.5) * 2.0
            })
            .collect()
    }

    fn rel_err(a: &[f32], b: &[f32]) -> f32 {
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (x, y) in a.iter().zip(b) {
            num += ((x - y) as f64).powi(2);
            den += (*y as f64).powi(2);
        }
        (num / den.max(1e-20)).sqrt() as f32
    }

    #[test]
    fn fwht_128_and_q2_0_g128_cpu_roundtrip() -> Result<()> {
        let (m, n, k) = (5usize, 192usize, 256usize);
        let x = det(m * k, 303);
        let w = det(n * k, 404);
        let sign_bits: Vec<u8> = (0..k / 8).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();

        let mut x_rot = vec![0.0f32; m * k];
        let mut w_rot = vec![0.0f32; n * k];
        fwht_128_signed_cpu(&x, &sign_bits, m, k, &mut x_rot);
        fwht_128_signed_cpu(&w, &sign_bits, n, k, &mut w_rot);

        let row_bytes = (k / BONSAI_BLOCK_ELEMS) * BONSAI_BLOCK_BYTES;
        let mut blocks = vec![0u8; n * row_bytes];
        for r in 0..n {
            encode_q2_0_g128_row_exact(
                &w_rot[r * k..(r + 1) * k],
                k,
                &mut blocks[r * row_bytes..(r + 1) * row_bytes],
            );
        }

        let mut want = vec![0.0f32; m * n];
        q2_0_g128_matmul_scalar(&x_rot, &blocks, m, n, k, &mut want);

        let bw = BonsaiQ2Weight::from_raw(&blocks, &sign_bits, n, k, &Device::Cpu)?;
        let xt = Tensor::from_vec(x.clone(), (m, k), &Device::Cpu)?;
        let got = bw.forward(&xt)?.flatten_all()?.to_vec1::<f32>()?;
        assert!(rel_err(&got, &want) < 1e-4);

        let nvfp4 = bw.to_nvfp4()?;
        let y_fp4 = nvfp4
            .forward(&Tensor::from_vec(x_rot, (m, k), &Device::Cpu)?)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        // E2M1 codes are bit-exact for {-1, 0, +1}, while FP16 group scale -> 3-mantissa-bit E4M3FN introduces <= ~3-5% scale rounding.
        assert!(rel_err(&y_fp4, &want) < 0.05, "NVFP4 promotion err {}", rel_err(&y_fp4, &want));
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn bonsai_cuda_matches_cpu_scalar() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let (m, n, k) = (96usize, 130usize, 512usize);
        let x = det(m * k, 11);
        let w = det(n * k, 22);
        let u = det(n * k, 33);
        let sign_bits: Vec<u8> = (0..k / 8).map(|i| ((i * 53 + 7) & 0xFF) as u8).collect();
        let mut w_rot = vec![0.0f32; n * k];
        let mut u_rot = vec![0.0f32; n * k];
        fwht_128_signed_cpu(&w, &sign_bits, n, k, &mut w_rot);
        fwht_128_signed_cpu(&u, &sign_bits, n, k, &mut u_rot);
        let row_bytes = (k / BONSAI_BLOCK_ELEMS) * BONSAI_BLOCK_BYTES;
        let mut blocks = vec![0u8; n * row_bytes];
        let mut blocks_u = vec![0u8; n * row_bytes];
        for r in 0..n {
            encode_q2_0_g128_row_exact(
                &w_rot[r * k..(r + 1) * k],
                k,
                &mut blocks[r * row_bytes..(r + 1) * row_bytes],
            );
            encode_q2_0_g128_row_exact(
                &u_rot[r * k..(r + 1) * k],
                k,
                &mut blocks_u[r * row_bytes..(r + 1) * row_bytes],
            );
        }
        let bw_cpu = BonsaiQ2Weight::from_raw(&blocks, &sign_bits, n, k, &Device::Cpu)?;
        let bu_cpu = BonsaiQ2Weight::from_raw(&blocks_u, &sign_bits, n, k, &Device::Cpu)?;
        let bw_gpu = BonsaiQ2Weight::from_raw(&blocks, &sign_bits, n, k, &dev)?;
        let bu_gpu = BonsaiQ2Weight::from_raw(&blocks_u, &sign_bits, n, k, &dev)?;

        for rows in [1usize, 5usize, 16usize, 17usize, 64usize, 96usize] {
            let x_slice = &x[..rows * k];
            let xc = Tensor::from_vec(x_slice.to_vec(), (rows, k), &Device::Cpu)?;
            let xg = xc.to_device(&dev)?;
            let yc = bw_cpu.forward(&xc)?.flatten_all()?.to_vec1::<f32>()?;
            let yg = bw_gpu
                .forward(&xg)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let err = rel_err(&yg, &yc);
            let tol = if rows > crate::quantized::w8a16::TILE16_MAX_ROWS {
                1e-2
            } else {
                1e-4
            };
            assert!(err < tol, "CUDA Bonsai M={rows} rel_err={err} >= {tol}");

            if rows <= 8 {
                let gc = crate::decoder_ops::silu_mul(&bw_cpu.forward(&xc)?, &bu_cpu.forward(&xc)?)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let gg = BonsaiQ2Weight::forward_pair_silu(&bw_gpu, &bu_gpu, &xg)?
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let gerr = rel_err(&gg, &gc);
                assert!(gerr < 1e-4, "CUDA Bonsai GUS M={rows} rel_err={gerr}");
            }
        }
        let dqc = bw_cpu.dequantize_rotated()?.flatten_all()?.to_vec1::<f32>()?;
        let dqg = bw_gpu
            .dequantize_rotated()?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert!(rel_err(&dqg, &dqc) < 1e-6);
        Ok(())
    }
}
