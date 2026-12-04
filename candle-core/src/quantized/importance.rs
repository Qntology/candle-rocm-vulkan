//! Importance-weighted GGML block encoder (`Q8_0`, `Q6K`, `Q5K`, `Q4K`, `F32`, `F16`, `BF16`).
//!
//! Uses `w = rms(block) + |x|` (optionally scaled by per-column `importance` / `imatrix`)
//! with closed-form weighted least-squares scale fitting and ties-to-even rounding.

use crate::quantized::ggml_file::qtensor_from_ggml;
use crate::quantized::k_quants::{QK8_0, QK_K};
use crate::quantized::GgmlDType;
use crate::{bail, Device, Result};
use half::f16;
use rayon::prelude::*;

const PAR_ELEMS: usize = 1 << 16;

/// Returns whether [`encode`] supports `dtype`.
pub fn supported(dtype: GgmlDType) -> bool {
    matches!(
        dtype,
        GgmlDType::F32
            | GgmlDType::F16
            | GgmlDType::BF16
            | GgmlDType::Q8_0
            | GgmlDType::Q6K
            | GgmlDType::Q5K
            | GgmlDType::Q4K
    )
}

/// Encodes row-major `xs` (`[rows, cols]`) into GGML bytes of `dtype`.
/// Optional per-column `importance` (`[cols]`, non-negative finite) weights the block scale fit.
pub fn encode(
    xs: &[f32],
    cols: usize,
    dtype: GgmlDType,
    importance: Option<&[f32]>,
) -> Result<Vec<u8>> {
    if cols == 0 || !xs.len().is_multiple_of(cols) {
        bail!("elements ({}) not divisible by cols={cols}", xs.len());
    }
    if !supported(dtype) {
        bail!("importance::encode: unsupported dtype {dtype:?} (Q8_0, Q6K, Q5K, Q4K, F16, BF16, F32)");
    }
    if !cols.is_multiple_of(dtype.block_size()) {
        bail!("cols={cols} is not a multiple of {dtype:?} block size {}", dtype.block_size());
    }
    if let Some(w) = importance {
        if w.len() != cols {
            bail!("importance length {} != cols {cols}", w.len());
        }
        if w.iter().any(|v| !v.is_finite() || *v < 0.0) {
            bail!("importance contains negative or non-finite values");
        }
    }
    Ok(match dtype {
        GgmlDType::F32 => xs.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlDType::F16 => xs
            .iter()
            .flat_map(|v| f16::from_f32(*v).to_bits().to_le_bytes())
            .collect(),
        GgmlDType::BF16 => xs
            .iter()
            .flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes())
            .collect(),
        _ => {
            let per = (PAR_ELEMS / cols).max(1) * cols;
            let parts: Vec<Vec<u8>> = xs
                .par_chunks(per)
                .map(|rows| {
                    let mut out =
                        Vec::with_capacity(rows.len() / dtype.block_size() * dtype.type_size());
                    for row in rows.chunks_exact(cols) {
                        encode_row(row, dtype, importance, &mut out);
                    }
                    out
                })
                .collect();
            parts.concat()
        }
    })
}

fn encode_row(row: &[f32], dtype: GgmlDType, importance: Option<&[f32]>, out: &mut Vec<u8>) {
    let bs = dtype.block_size();
    for (b, x) in row.chunks_exact(bs).enumerate() {
        let colw = importance.map(|w| &w[b * bs..(b + 1) * bs]);
        match dtype {
            GgmlDType::Q8_0 => q8_0(x, colw, out),
            GgmlDType::Q6K => q6_k(x, colw, out),
            GgmlDType::Q5K => q45_k(x, colw, 31, out),
            GgmlDType::Q4K => q45_k(x, colw, 15, out),
            _ => unreachable!("checked by supported()"),
        }
    }
}

#[inline]
fn block_importance(x: &[f32], colw: Option<&[f32]>, w: &mut [f32]) {
    crate::quantized::nvfp::compute_importance(x, colw, w);
}

pub(crate) fn fit_symmetric(x: &[f32], w: &[f32], nmax: i32, qmin: i32) -> f32 {
    let amax = x.iter().fold(0f32, |a, v| a.max(v.abs()));
    if !(amax > 0.0) {
        return 0.0;
    }
    let (lo, hi) = (qmin as f32, nmax as f32);
    let (mut best_err, mut best_d) = (f32::INFINITY, 0f32);
    for s in -9..=9 {
        let inv = (nmax as f32 + 0.1 * s as f32) / amax;
        let (mut num, mut den) = (0f32, 0f32);
        for (&xi, &wi) in x.iter().zip(w) {
            let q = (xi * inv).round_ties_even().clamp(lo, hi);
            num += wi * xi * q;
            den += wi * q * q;
        }
        let d = if den > 0.0 { num / den } else { 0.0 };
        let mut err = 0f32;
        for (&xi, &wi) in x.iter().zip(w) {
            let q = (xi * inv).round_ties_even().clamp(lo, hi);
            let e = d * q - xi;
            err += wi * e * e;
        }
        if err < best_err {
            best_err = err;
            best_d = d;
        }
    }
    best_d
}

pub(crate) fn fit_asymmetric(x: &[f32], w: &[f32], nmax: i32) -> (f32, f32) {
    let lo = x.iter().fold(0f32, |a, &v| a.min(v));
    let hi = x.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v));
    let range = hi - lo;
    let safe = if range > 0.0 { range } else { 1.0 };
    let sum_w: f32 = w.iter().sum();
    let sum_x: f32 = w.iter().zip(x).map(|(a, b)| a * b).sum();
    let top = nmax as f32;
    let (mut best_err, mut best_d, mut best_m) = (f32::INFINITY, 0f32, 0f32);
    for s in 0..=20 {
        let inv = (top - 1.0 + 0.1 * s as f32) / safe;
        let (mut sl, mut sl2, mut sxl) = (0f32, 0f32, 0f32);
        for (&xi, &wi) in x.iter().zip(w) {
            let q = ((xi - lo) * inv).round_ties_even().clamp(0.0, top);
            sl += wi * q;
            sl2 += wi * q * q;
            sxl += wi * xi * q;
        }
        let det = sum_w * sl2 - sl * sl;
        let scale_only = || if sl2 > 0.0 { sxl / sl2 } else { 0.0 };
        let (mut d, mut off) = if det > 0.0 {
            ((sum_w * sxl - sum_x * sl) / det, (sl2 * sum_x - sl * sxl) / det)
        } else if sl2 > 0.0 {
            (scale_only(), 0.0)
        } else {
            (0.0, if sum_w > 0.0 { (sum_x / sum_w).min(0.0) } else { 0.0 })
        };
        if off > 0.0 {
            d = scale_only();
            off = 0.0;
        }
        let mut err = 0f32;
        for (&xi, &wi) in x.iter().zip(w) {
            let q = ((xi - lo) * inv).round_ties_even().clamp(0.0, top);
            let e = d * q + off - xi;
            err += wi * e * e;
        }
        if err < best_err {
            best_err = err;
            best_d = d;
            best_m = -off;
        }
    }
    (best_d.max(0.0), best_m.max(0.0))
}

fn super_scale<const N: usize>(v: &[f32; N], levels: u8) -> (f16, [u8; N]) {
    let max = v.iter().fold(0f32, |a, &b| a.max(b));
    let mut idx = [0u8; N];
    if !(max > 0.0) {
        return (f16::ZERO, idx);
    }
    let top = levels as f32;
    let mut d = f16::from_f32(max / top);
    if d.to_f32() * top < max {
        d = f16::from_bits(d.to_bits() + 1);
    }
    let df = d.to_f32();
    for (i, &x) in v.iter().enumerate() {
        idx[i] = (x / df).round_ties_even().clamp(0.0, top) as u8;
    }
    (d, idx)
}

fn scale_min_k4(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn q8_0(x: &[f32], colw: Option<&[f32]>, out: &mut Vec<u8>) {
    let mut w = [0f32; QK8_0];
    block_importance(x, colw, &mut w);
    let d = f16::from_f32(fit_symmetric(x, &w, 127, -127).max(0.0));
    let df = d.to_f32();
    out.extend_from_slice(&d.to_bits().to_le_bytes());
    for &xi in x {
        let q = if df == 0.0 {
            0
        } else {
            (xi / df).round_ties_even().clamp(-127.0, 127.0) as i8
        };
        out.push(q as u8);
    }
}

fn q45_k(x: &[f32], colw: Option<&[f32]>, nmax: i32, out: &mut Vec<u8>) {
    let mut w = [0f32; 32];
    let (mut ds, mut ms) = ([0f32; 8], [0f32; 8]);
    for j in 0..8 {
        let xb = &x[32 * j..32 * j + 32];
        block_importance(xb, colw.map(|c| &c[32 * j..32 * j + 32]), &mut w);
        (ds[j], ms[j]) = fit_asymmetric(xb, &w, nmax);
    }
    let (d, ls) = super_scale(&ds, 63);
    let (dmin, lm) = super_scale(&ms, 63);
    let mut scales = [0u8; 12];
    for j in 0..8 {
        if j < 4 {
            scales[j] = ls[j];
            scales[j + 4] = lm[j];
        } else {
            scales[j + 4] = (ls[j] & 0xF) | ((lm[j] & 0xF) << 4);
            scales[j - 4] |= (ls[j] >> 4) << 6;
            scales[j] |= (lm[j] >> 4) << 6;
        }
    }
    let (df, dmf) = (d.to_f32(), dmin.to_f32());
    let top = nmax as f32;
    let mut l = [0u8; QK_K];
    for j in 0..8 {
        let (sc, m) = scale_min_k4(j, &scales);
        let dd = df * sc as f32;
        let dm = dmf * m as f32;
        if dd == 0.0 {
            continue;
        }
        for i in 0..32 {
            l[32 * j + i] = ((x[32 * j + i] + dm) / dd).round_ties_even().clamp(0.0, top) as u8;
        }
    }
    out.extend_from_slice(&d.to_bits().to_le_bytes());
    out.extend_from_slice(&dmin.to_bits().to_le_bytes());
    out.extend_from_slice(&scales);
    let mut qs = [0u8; QK_K / 2];
    if nmax == 31 {
        let mut qh = [0u8; QK_K / 8];
        let (mut m1, mut m2) = (1u8, 2u8);
        for n in (0..QK_K).step_by(64) {
            for j in 0..32 {
                let (mut l1, mut l2) = (l[n + j], l[n + j + 32]);
                if l1 > 15 {
                    l1 -= 16;
                    qh[j] |= m1;
                }
                if l2 > 15 {
                    l2 -= 16;
                    qh[j] |= m2;
                }
                qs[n / 2 + j] = l1 | (l2 << 4);
            }
            m1 <<= 2;
            m2 <<= 2;
        }
        out.extend_from_slice(&qh);
    } else {
        for n in (0..QK_K).step_by(64) {
            for j in 0..32 {
                qs[n / 2 + j] = l[n + j] | (l[n + j + 32] << 4);
            }
        }
    }
    out.extend_from_slice(&qs);
}

fn q6_k(x: &[f32], colw: Option<&[f32]>, out: &mut Vec<u8>) {
    let mut w = [0f32; 16];
    let mut ds = [0f32; 16];
    for s in 0..16 {
        let xb = &x[16 * s..16 * s + 16];
        block_importance(xb, colw.map(|c| &c[16 * s..16 * s + 16]), &mut w);
        ds[s] = fit_symmetric(xb, &w, 31, -32).max(0.0);
    }
    let max = ds.iter().fold(0f32, |a, &b| a.max(b));
    let mut scales = [0i8; 16];
    let mut d = f16::ZERO;
    if max > 0.0 {
        d = f16::from_f32(-max / 128.0);
        if d.to_f32().abs() * 128.0 < max {
            d = f16::from_bits(d.to_bits() + 1);
        }
        let df = d.to_f32();
        for s in 0..16 {
            scales[s] = (ds[s] / df).round_ties_even().clamp(-128.0, 127.0) as i8;
        }
    }
    let df = d.to_f32();
    let mut l = [32u8; QK_K];
    for s in 0..16 {
        let dd = df * scales[s] as f32;
        if dd == 0.0 {
            continue;
        }
        for i in 0..16 {
            let q = (x[16 * s + i] / dd).round_ties_even().clamp(-32.0, 31.0) as i32;
            l[16 * s + i] = (q + 32) as u8;
        }
    }
    let (mut ql, mut qh) = ([0u8; QK_K / 2], [0u8; QK_K / 4]);
    for (half, j) in (0..QK_K).step_by(128).enumerate() {
        for k in 0..32 {
            let (a, b, c, e) = (l[j + k], l[j + k + 32], l[j + k + 64], l[j + k + 96]);
            ql[64 * half + k] = (a & 0xF) | ((c & 0xF) << 4);
            ql[64 * half + k + 32] = (b & 0xF) | ((e & 0xF) << 4);
            qh[32 * half + k] = (a >> 4) | ((b >> 4) << 2) | ((c >> 4) << 4) | ((e >> 4) << 6);
        }
    }
    out.extend_from_slice(&ql);
    out.extend_from_slice(&qh);
    out.extend(scales.iter().map(|s| *s as u8));
    out.extend_from_slice(&d.to_bits().to_le_bytes());
}

/// Decodes GGML bytes (`[rows, cols]`) to `Vec<f32>` via candle's dequantizer.
pub fn decode(dtype: GgmlDType, bytes: &[u8], rows: usize, cols: usize) -> Result<Vec<f32>> {
    let half = |b: &[u8]| u16::from_le_bytes([b[0], b[1]]);
    Ok(match dtype {
        GgmlDType::F32 => bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        GgmlDType::BF16 => bytes
            .chunks_exact(2)
            .map(|b| f32::from_bits((half(b) as u32) << 16))
            .collect(),
        GgmlDType::F16 => bytes
            .chunks_exact(2)
            .map(|b| f16::from_bits(half(b)).to_f32())
            .collect(),
        _ => {
            let mut words = vec![0u32; bytes.len().div_ceil(4)];
            let (_, raw, _) = unsafe { words.align_to_mut::<u8>() };
            raw[..bytes.len()].copy_from_slice(bytes);
            let q = qtensor_from_ggml(dtype, &raw[..bytes.len()], vec![rows, cols], &Device::Cpu)?;
            q.dequantize(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heavy(rows: usize, cols: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.max(1);
        (0..rows * cols)
            .map(|i| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                let base = ((s as f32 / u32::MAX as f32) - 0.5) * 0.04;
                if i % 97 == 0 { base * 6.0 } else { base }
            })
            .collect()
    }

    fn rel(a: &[f32], b: &[f32]) -> f32 {
        let (mut num, mut den) = (0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            num += ((x - y) as f64).powi(2);
            den += (*y as f64).powi(2);
        }
        (num / den.max(1e-30)).sqrt() as f32
    }

    #[test]
    fn importance_ggml_roundtrip_and_column_weighting() -> Result<()> {
        let cols = 512;
        let xs = heavy(32, cols, 17);
        let imp: Vec<f32> = (0..cols).map(|c| if c % 2 == 0 { 100.0 } else { 1.0 }).collect();
        let even = |v: &[f32]| -> Vec<f32> { v.iter().step_by(2).copied().collect() };
        for dtype in [GgmlDType::Q4K, GgmlDType::Q5K, GgmlDType::Q6K, GgmlDType::Q8_0] {
            let plain = decode(dtype, &encode(&xs, cols, dtype, None)?, 32, cols)?;
            let weighted = decode(dtype, &encode(&xs, cols, dtype, Some(&imp))?, 32, cols)?;
            let e_plain = rel(&even(&plain), &even(&xs));
            let e_weighted = rel(&even(&weighted), &even(&xs));
            assert!(e_weighted < e_plain, "{dtype:?}: weighted {e_weighted} vs plain {e_plain}");
        }
        Ok(())
    }
}
