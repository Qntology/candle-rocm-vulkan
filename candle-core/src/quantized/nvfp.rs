//! Planar NVFP4 (E2M1 + 16-elem OCP E4M3 block scale + f32 row scale) and
//! Planar NVFP8 (OCP E4M3FN + f32 row scale) quantized linear weights.
//!
//! All data lives in a single 256-byte-aligned planar buffer `[qdata | bscale | rscale]`
//! compatible with:
//! * HuggingFace modelopt / compressed-tensors checkpoints (`from_safetensors_parts`,
//!   `from_safetensors_tensors`);
//! * `kernels/w8a16_impl.h` (`w8a16_nvfp4_{mv,dq}`, `w8a16_nvfp8_{mv,dq}`) on ROCm (hipcc) and
//!   CUDA (NVRTC), plus 32 MiB tiled prefill dequantization + GEMM on ROCm;
//! * CPU scalar dequantization & matmul (bit-exact with `accel::formats` OCP E4M3FN & E2M1),
//!   plus native Vulkan compute shaders (`vulkan_backend::nvfp`).

use crate::accel::formats::{e4m3_to_f32, f32_to_e4m3, f32_to_fp4, fp4_to_f32};
use crate::{bail, DType, Device, Result, Tensor};
use rayon::prelude::*;

/// Raw safetensors-compatible encoded components for a 2D NVFP4 / NVFP8 weight `[rows, cols]`.
#[derive(Debug, Clone)]
pub struct NvfpEncodedParts {
    pub format: NvfpFormat,
    pub rows: usize,
    pub cols: usize,
    pub qdata: Vec<u8>,
    pub bscale: Option<Vec<u8>>,
    pub rscale: Vec<f32>,
}

impl NvfpEncodedParts {
    /// Packs the encoded components into a 256-byte-aligned [`NvfpWeight`] on `device`.
    pub fn to_weight(&self, device: &Device) -> Result<NvfpWeight> {
        NvfpWeight::from_safetensors_parts(
            &self.qdata,
            self.bscale.as_deref(),
            &self.rscale,
            self.rows,
            self.cols,
            self.format,
            device,
        )
    }
}

/// Computes column importance weights for scale search.
///
/// When `colw` (diagonal activation Hessian `E[x^2]` from `imatrix`) is supplied, uses pure
/// Hessian-diagonal weighting `colw[j] + 1e-4 * mean(colw)` so quantization minimizes true
/// output MSE `||(W - W_q) X^T||^2`; otherwise falls back to weight-magnitude `rms(x) + |x[j]|`.
pub fn compute_importance(x: &[f32], colw: Option<&[f32]>, w: &mut [f32]) {
    debug_assert_eq!(x.len(), w.len());
    if x.is_empty() {
        return;
    }
    if let Some(c) = colw {
        debug_assert_eq!(c.len(), x.len());
        let sum: f32 = c.iter().filter(|v| v.is_finite() && **v >= 0.0).sum();
        if sum > 0.0 && sum.is_finite() {
            let floor = 1e-4 * (sum / c.len() as f32);
            for (wi, &ci) in w.iter_mut().zip(c) {
                *wi = if ci.is_finite() && ci > 0.0 {
                    ci + floor
                } else {
                    floor
                };
            }
            return;
        }
    }
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
    for (wi, &xi) in w.iter_mut().zip(x) {
        *wi = rms + xi.abs();
    }
}

/// Searches least-squares optimal `(bscale_codes, packed_qdata, weighted_err)` for a single row of
/// `NVFP4` blocks given fixed row global scale `g` and precomputed per-column importance `w_row`.
fn encode_nvfp4_row_with_g(
    row: &[f32],
    w_row: &[f32],
    g: f32,
    r_bscale: &mut Vec<u8>,
    r_qdata: &mut Vec<u8>,
) -> f64 {
    const BMULTS: [f32; 13] = [
        0.72, 0.80, 0.86, 0.90, 0.94, 0.97, 1.00, 1.03, 1.07, 1.12, 1.18, 1.28, 1.40,
    ];
    let nblk = row.len() / 16;
    r_bscale.clear();
    r_qdata.clear();
    let mut total_err = 0.0f64;

    for b in 0..nblk {
        let sub = &row[b * 16..(b + 1) * 16];
        let w = &w_row[b * 16..(b + 1) * 16];
        let bm = sub.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        if !(bm > 0.0) || !(g > 0.0) {
            r_bscale.push(0u8);
            r_qdata.extend_from_slice(&[0u8; 8]);
            continue;
        }

        let sb0 = bm / 6.0 / g;
        let mut best_err = f64::INFINITY;
        let mut best_sb = f32_to_e4m3(sb0.min(448.0));
        let mut best_codes = [0u32; 16];

        let try_sb = |sb_cand: u8, best_err: &mut f64, best_sb: &mut u8, best_codes: &mut [u32; 16]| {
            let eff = e4m3_to_f32(sb_cand) * g;
            if !(eff > 0.0) {
                return;
            }
            let mut codes = [0u32; 16];
            let mut err = 0.0f64;
            for i in 0..16 {
                let c = f32_to_fp4(sub[i] / eff);
                codes[i] = c;
                let d = (sub[i] - eff * fp4_to_f32(c)) as f64;
                err += (w[i] as f64) * d * d;
            }
            if err < *best_err {
                *best_err = err;
                *best_sb = sb_cand;
                *best_codes = codes;
            }
        };

        for &m in &BMULTS {
            let mut sb_cur = f32_to_e4m3((sb0 * m).min(448.0));
            try_sb(sb_cur, &mut best_err, &mut best_sb, &mut best_codes);
            // 2-round alternating least-squares refinement for tighter E4M3 block scale.
            for _ in 0..2 {
                let eff_cur = e4m3_to_f32(sb_cur) * g;
                if !(eff_cur > 0.0) {
                    break;
                }
                let mut num = 0.0f64;
                let mut den = 0.0f64;
                for i in 0..16 {
                    let c = f32_to_fp4(sub[i] / eff_cur);
                    let qf = fp4_to_f32(c) as f64;
                    let wi = w[i] as f64;
                    num += wi * (sub[i] as f64) * qf;
                    den += wi * qf * qf;
                }
                let eff_opt = if den > 0.0 {
                    ((num / den) as f32).max(0.0)
                } else {
                    eff_cur
                };
                let sb_next = f32_to_e4m3((eff_opt / g).min(448.0));
                if sb_next == sb_cur {
                    break;
                }
                try_sb(sb_next, &mut best_err, &mut best_sb, &mut best_codes);
                sb_cur = sb_next;
            }
        }
        if best_err.is_finite() {
            total_err += best_err;
        }
        r_bscale.push(best_sb);
        for pair in 0..8 {
            let c0 = best_codes[pair * 2];
            let c1 = best_codes[pair * 2 + 1];
            r_qdata.push(((c0 & 0x0f) | ((c1 & 0x0f) << 4)) as u8);
        }
    }
    total_err
}

/// Encodes row-major `xs [rows, cols]` into NVFP4 (E2M1 packed 2/byte LSB-first + 16-elem OCP E4M3FN block scales + per-row `f32` global scale)
/// using importance-weighted joint row-scale + 2-round alternating least-squares block-scale search.
pub fn encode_nvfp4_rows(
    xs: &[f32],
    cols: usize,
    importance: Option<&[f32]>,
) -> Result<NvfpEncodedParts> {
    if cols == 0 || !cols.is_multiple_of(16) || !xs.len().is_multiple_of(cols) {
        bail!(
            "encode_nvfp4_rows: elements ({}) / cols ({cols}) must be positive and divisible by 16",
            xs.len()
        );
    }
    if let Some(imp) = importance {
        if imp.len() != cols {
            bail!("encode_nvfp4_rows: importance len {} != cols {cols}", imp.len());
        }
        if imp.iter().any(|v| !v.is_finite() || *v < 0.0) {
            bail!("encode_nvfp4_rows: importance contains negative or non-finite values");
        }
    }
    let rows = xs.len() / cols;
    let nblk = cols / 16;
    const GMULTS: [f32; 5] = [0.88, 0.94, 1.00, 1.06, 1.14];

    let row_results: Vec<(f32, Vec<u8>, Vec<u8>)> = xs
        .par_chunks_exact(cols)
        .map(|row| {
            let am = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            if !(am > 0.0) {
                return (1.0f32, vec![0u8; nblk], vec![0u8; cols / 2]);
            }
            let mut w_row = vec![0.0f32; cols];
            compute_importance(row, importance, &mut w_row);
            let g0 = am / 2400.0;
            let mut best_err = f64::INFINITY;
            let mut best_g = g0;
            let mut best_bs = Vec::with_capacity(nblk);
            let mut best_q = Vec::with_capacity(cols / 2);
            let mut cand_bs = Vec::with_capacity(nblk);
            let mut cand_q = Vec::with_capacity(cols / 2);

            for &gm in &GMULTS {
                let g = g0 * gm;
                let err = encode_nvfp4_row_with_g(row, &w_row, g, &mut cand_bs, &mut cand_q);
                if err < best_err {
                    best_err = err;
                    best_g = g;
                    std::mem::swap(&mut best_bs, &mut cand_bs);
                    std::mem::swap(&mut best_q, &mut cand_q);
                }
            }
            (best_g, best_bs, best_q)
        })
        .collect();

    let mut qdata = Vec::with_capacity(rows * (cols / 2));
    let mut bscale = Vec::with_capacity(rows * nblk);
    let mut rscale = Vec::with_capacity(rows);
    for (g, bs, rq) in row_results {
        rscale.push(g);
        bscale.extend_from_slice(&bs);
        qdata.extend_from_slice(&rq);
    }
    Ok(NvfpEncodedParts {
        format: NvfpFormat::Nvfp4,
        rows,
        cols,
        qdata,
        bscale: Some(bscale),
        rscale,
    })
}

/// Computes lower triangular Cholesky factor `L_inv` of `(H_sym + damp * diag_mean * I)^{-1}` such
/// that `H_damped^{-1} = L_inv * L_inv^T` (used by column-sequential GPTQ error compensation).
fn gptq_cholesky_hinv(h_block: &[f32], bdim: usize) -> Option<Vec<f64>> {
    if bdim == 0 || h_block.len() != bdim * bdim {
        return None;
    }
    let mut trace = 0.0f64;
    for i in 0..bdim {
        trace += h_block[i * bdim + i].max(0.0) as f64;
    }
    let diag_mean = (trace / bdim as f64).max(1e-8);

    for damp in [0.01f64, 0.05, 0.25, 1.0] {
        // 1) Lower Cholesky L of damped Hessian: H + damp*diag_mean*I = L * L^T
        let mut l = vec![0.0f64; bdim * bdim];
        let mut ok = true;
        for i in 0..bdim {
            for j in 0..=i {
                let h_ij = 0.5 * (h_block[i * bdim + j] as f64 + h_block[j * bdim + i] as f64);
                let mut sum = if i == j { h_ij + damp * diag_mean } else { h_ij };
                for k in 0..j {
                    sum -= l[i * bdim + k] * l[j * bdim + k];
                }
                if i == j {
                    if !(sum > 1e-18) || !sum.is_finite() {
                        ok = false;
                        break;
                    }
                    l[i * bdim + i] = sum.sqrt();
                } else {
                    l[i * bdim + j] = sum / l[j * bdim + j];
                }
            }
            if !ok {
                break;
            }
        }
        if !ok {
            continue;
        }
        // 2) Invert lower triangular L -> l_inv (lower triangular)
        let mut l_inv = vec![0.0f64; bdim * bdim];
        for i in 0..bdim {
            let d = l[i * bdim + i];
            l_inv[i * bdim + i] = 1.0 / d;
            for j in 0..i {
                let mut sum = 0.0f64;
                for k in j..i {
                    sum -= l[i * bdim + k] * l_inv[k * bdim + j];
                }
                l_inv[i * bdim + j] = sum / d;
            }
        }
        // 3) H_inv = l_inv^T * l_inv (symmetric positive definite)
        let mut h_inv = vec![0.0f64; bdim * bdim];
        for i in 0..bdim {
            for j in 0..=i {
                let mut sum = 0.0f64;
                for k in i..bdim {
                    sum += l_inv[k * bdim + i] * l_inv[k * bdim + j];
                }
                h_inv[i * bdim + j] = sum;
                h_inv[j * bdim + i] = sum;
            }
        }
        // 4) Lower Cholesky L_hinv of H_inv = L_hinv * L_hinv^T
        let mut chol = vec![0.0f64; bdim * bdim];
        for i in 0..bdim {
            for j in 0..=i {
                let mut sum = h_inv[i * bdim + j];
                for k in 0..j {
                    sum -= chol[i * bdim + k] * chol[j * bdim + k];
                }
                if i == j {
                    if !(sum > 1e-18) || !sum.is_finite() {
                        ok = false;
                        break;
                    }
                    chol[i * bdim + i] = sum.sqrt();
                } else {
                    chol[i * bdim + j] = sum / chol[j * bdim + j];
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            return Some(chol);
        }
    }
    None
}

fn block_hessian_output_error(
    orig: &[f32],
    quant: &[f32],
    h_blocks: &[f32],
    bdim: usize,
) -> f64 {
    let nblocks = orig.len() / bdim;
    let mut err = 0.0f64;
    for b in 0..nblocks {
        let hb = &h_blocks[b * bdim * bdim..(b + 1) * bdim * bdim];
        let o = &orig[b * bdim..(b + 1) * bdim];
        let q = &quant[b * bdim..(b + 1) * bdim];
        for i in 0..bdim {
            let di = (o[i] - q[i]) as f64;
            let row = &hb[i * bdim..(i + 1) * bdim];
            let mut dot = 0.0f64;
            for j in 0..bdim {
                dot += (row[j] as f64) * ((o[j] - q[j]) as f64);
            }
            err += di * dot;
        }
    }
    err
}

/// Hessian-aware GPTQ Cholesky encoder for planar `NVFP4` (`E2M1` + 16-elem `E4M3` block scale +
/// `f32` row scale), producing the **exact same runtime binary format** with zero runtime cost.
///
/// `h_blocks` stores `(cols / block_dim)` symmetric `[block_dim, block_dim]` Hessians `X_b^T X_b`.
/// Compares each row's exact quadratic output error against importance-weighted baseline and keeps
/// whichever has strictly lower `(w - w_q)^T H (w - w_q)`.
pub fn encode_nvfp4_rows_gptq(
    xs: &[f32],
    cols: usize,
    block_dim: usize,
    h_blocks: &[f32],
) -> Result<NvfpEncodedParts> {
    if cols == 0 || !cols.is_multiple_of(16) || !xs.len().is_multiple_of(cols) {
        bail!(
            "encode_nvfp4_rows_gptq: invalid shape elements={} cols={cols}",
            xs.len()
        );
    }
    if block_dim == 0 || !block_dim.is_multiple_of(16) || !cols.is_multiple_of(block_dim) {
        bail!("encode_nvfp4_rows_gptq: block_dim={block_dim} must be >= 16, multiple of 16, and divide cols={cols}");
    }
    let n_hblocks = cols / block_dim;
    if h_blocks.len() != n_hblocks * block_dim * block_dim {
        bail!(
            "encode_nvfp4_rows_gptq: h_blocks len {} != expected {}",
            h_blocks.len(),
            n_hblocks * block_dim * block_dim
        );
    }
    let mut diag_imp = vec![0.0f32; cols];
    for b in 0..n_hblocks {
        let hb = &h_blocks[b * block_dim * block_dim..(b + 1) * block_dim * block_dim];
        for i in 0..block_dim {
            diag_imp[b * block_dim + i] = hb[i * block_dim + i].max(0.0);
        }
    }
    let baseline = encode_nvfp4_rows(xs, cols, Some(&diag_imp))?;
    let chols: Vec<Option<Vec<f64>>> = (0..n_hblocks)
        .map(|b| gptq_cholesky_hinv(&h_blocks[b * block_dim * block_dim..(b + 1) * block_dim * block_dim], block_dim))
        .collect();
    if chols.iter().all(|c| c.is_none()) {
        return Ok(baseline);
    }

    let rows = xs.len() / cols;
    let nblk16 = cols / 16;
    let q_row_bytes = cols / 2;

    let row_results: Vec<(f32, Vec<u8>, Vec<u8>)> = (0..rows)
        .into_par_iter()
        .map(|r| {
            let row = &xs[r * cols..(r + 1) * cols];
            let base_g = baseline.rscale[r];
            let base_bs = &baseline.bscale.as_ref().unwrap()[r * nblk16..(r + 1) * nblk16];
            let base_q = &baseline.qdata[r * q_row_bytes..(r + 1) * q_row_bytes];

            let am = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            if !(am > 0.0) || !(base_g > 0.0) {
                return (base_g, base_bs.to_vec(), base_q.to_vec());
            }

            // Reconstruct baseline decoded row to evaluate exact Hessian output error.
            let mut base_dec = vec![0.0f32; cols];
            for g in 0..nblk16 {
                let eff = e4m3_to_f32(base_bs[g]) * base_g;
                for pair in 0..8 {
                    let byte = base_q[g * 8 + pair];
                    base_dec[g * 16 + pair * 2] = fp4_to_f32((byte & 0x0f) as u32) * eff;
                    base_dec[g * 16 + pair * 2 + 1] = fp4_to_f32((byte >> 4) as u32) * eff;
                }
            }
            let err_base = block_hessian_output_error(row, &base_dec, h_blocks, block_dim);

            let g = base_g;
            let mut gptq_bs = vec![0u8; nblk16];
            let mut gptq_q = vec![0u8; q_row_bytes];
            let mut gptq_dec = vec![0.0f32; cols];
            let mut w_cur = row.iter().map(|&v| v as f64).collect::<Vec<f64>>();
            let sub16_per_hb = block_dim / 16;

            for b in 0..n_hblocks {
                let col0 = b * block_dim;
                let hb = &h_blocks[b * block_dim * block_dim..(b + 1) * block_dim * block_dim];
                let Some(chol) = &chols[b] else {
                    gptq_bs[col0 / 16..col0 / 16 + sub16_per_hb]
                        .copy_from_slice(&base_bs[col0 / 16..col0 / 16 + sub16_per_hb]);
                    gptq_q[col0 / 2..(col0 + block_dim) / 2]
                        .copy_from_slice(&base_q[col0 / 2..(col0 + block_dim) / 2]);
                    gptq_dec[col0..col0 + block_dim].copy_from_slice(&base_dec[col0..col0 + block_dim]);
                    continue;
                };
                for sg in 0..sub16_per_hb {
                    let g_off = sg * 16;
                    let g_idx = col0 / 16 + sg;
                    let mut sub_f32 = [0.0f32; 16];
                    let mut imp_f32 = [0.0f32; 16];
                    for i in 0..16 {
                        sub_f32[i] = w_cur[col0 + g_off + i] as f32;
                        imp_f32[i] = hb[(g_off + i) * block_dim + (g_off + i)].max(1e-12);
                    }
                    let mut one_bs = Vec::with_capacity(1);
                    let mut one_q = Vec::with_capacity(8);
                    let mut w_sub = [0.0f32; 16];
                    compute_importance(&sub_f32, Some(&imp_f32), &mut w_sub);
                    encode_nvfp4_row_with_g(&sub_f32, &w_sub, g, &mut one_bs, &mut one_q);
                    let sb = one_bs[0];
                    gptq_bs[g_idx] = sb;
                    let eff = (e4m3_to_f32(sb) * g) as f64;
                    let mut codes = [0u32; 16];
                    if eff > 0.0 {
                        for i in 0..16 {
                            let c_in_b = g_off + i;
                            let wc = w_cur[col0 + c_in_b];
                            let qcode = f32_to_fp4((wc / eff) as f32);
                            let qval = eff * (fp4_to_f32(qcode) as f64);
                            codes[i] = qcode;
                            gptq_dec[col0 + c_in_b] = qval as f32;
                            let delta = (wc - qval) / chol[c_in_b * block_dim + c_in_b];
                            for k in (c_in_b + 1)..block_dim {
                                w_cur[col0 + k] -= delta * chol[k * block_dim + c_in_b];
                            }
                        }
                    }
                    for pair in 0..8 {
                        gptq_q[g_idx * 8 + pair] =
                            ((codes[pair * 2] & 0x0f) | ((codes[pair * 2 + 1] & 0x0f) << 4)) as u8;
                    }
                }
            }
            let err_gptq = block_hessian_output_error(row, &gptq_dec, h_blocks, block_dim);
            if err_gptq < err_base {
                (g, gptq_bs, gptq_q)
            } else {
                (base_g, base_bs.to_vec(), base_q.to_vec())
            }
        })
        .collect();

    let mut qdata = Vec::with_capacity(rows * q_row_bytes);
    let mut bscale = Vec::with_capacity(rows * nblk16);
    let mut rscale = Vec::with_capacity(rows);
    for (g, bs, rq) in row_results {
        rscale.push(g);
        bscale.extend_from_slice(&bs);
        qdata.extend_from_slice(&rq);
    }
    Ok(NvfpEncodedParts {
        format: NvfpFormat::Nvfp4,
        rows,
        cols,
        qdata,
        bscale: Some(bscale),
        rscale,
    })
}

/// Hessian-aware GPTQ Cholesky encoder for planar `NVFP8` (`E4M3FN` + `f32` row scale),
/// producing the **exact same runtime binary format** with zero runtime cost.
pub fn encode_nvfp8_rows_gptq(
    xs: &[f32],
    cols: usize,
    block_dim: usize,
    h_blocks: &[f32],
) -> Result<NvfpEncodedParts> {
    if cols == 0 || !xs.len().is_multiple_of(cols) {
        bail!(
            "encode_nvfp8_rows_gptq: invalid shape elements={} cols={cols}",
            xs.len()
        );
    }
    if block_dim == 0 || !cols.is_multiple_of(block_dim) {
        bail!("encode_nvfp8_rows_gptq: block_dim={block_dim} must divide cols={cols}");
    }
    let n_hblocks = cols / block_dim;
    if h_blocks.len() != n_hblocks * block_dim * block_dim {
        bail!(
            "encode_nvfp8_rows_gptq: h_blocks len {} != expected {}",
            h_blocks.len(),
            n_hblocks * block_dim * block_dim
        );
    }
    let mut diag_imp = vec![0.0f32; cols];
    for b in 0..n_hblocks {
        let hb = &h_blocks[b * block_dim * block_dim..(b + 1) * block_dim * block_dim];
        for i in 0..block_dim {
            diag_imp[b * block_dim + i] = hb[i * block_dim + i].max(0.0);
        }
    }
    let baseline = encode_nvfp8_rows(xs, cols, Some(&diag_imp))?;
    let chols: Vec<Option<Vec<f64>>> = (0..n_hblocks)
        .map(|b| gptq_cholesky_hinv(&h_blocks[b * block_dim * block_dim..(b + 1) * block_dim * block_dim], block_dim))
        .collect();
    if chols.iter().all(|c| c.is_none()) {
        return Ok(baseline);
    }

    let rows = xs.len() / cols;
    let row_results: Vec<(f32, Vec<u8>)> = (0..rows)
        .into_par_iter()
        .map(|r| {
            let row = &xs[r * cols..(r + 1) * cols];
            let s = baseline.rscale[r];
            let base_q = &baseline.qdata[r * cols..(r + 1) * cols];
            let am = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            if !(am > 0.0) || !(s > 0.0) {
                return (s, base_q.to_vec());
            }
            let base_dec: Vec<f32> = base_q.iter().map(|&c| e4m3_to_f32(c) * s).collect();
            let err_base = block_hessian_output_error(row, &base_dec, h_blocks, block_dim);

            let mut gptq_q = vec![0u8; cols];
            let mut gptq_dec = vec![0.0f32; cols];
            let mut w_cur: Vec<f64> = row.iter().map(|&v| v as f64).collect();
            let s_f64 = s as f64;
            for b in 0..n_hblocks {
                let col0 = b * block_dim;
                let Some(chol) = &chols[b] else {
                    gptq_q[col0..col0 + block_dim].copy_from_slice(&base_q[col0..col0 + block_dim]);
                    gptq_dec[col0..col0 + block_dim].copy_from_slice(&base_dec[col0..col0 + block_dim]);
                    continue;
                };
                for c in 0..block_dim {
                    let wc = w_cur[col0 + c];
                    let qcode = f32_to_e4m3((wc / s_f64) as f32);
                    let qval = s_f64 * (e4m3_to_f32(qcode) as f64);
                    gptq_q[col0 + c] = qcode;
                    gptq_dec[col0 + c] = qval as f32;
                    let delta = (wc - qval) / chol[c * block_dim + c];
                    for k in (c + 1)..block_dim {
                        w_cur[col0 + k] -= delta * chol[k * block_dim + c];
                    }
                }
            }
            let err_gptq = block_hessian_output_error(row, &gptq_dec, h_blocks, block_dim);
            if err_gptq < err_base {
                (s, gptq_q)
            } else {
                (s, base_q.to_vec())
            }
        })
        .collect();

    let mut qdata = Vec::with_capacity(rows * cols);
    let mut rscale = Vec::with_capacity(rows);
    for (s, rq) in row_results {
        rscale.push(s);
        qdata.extend_from_slice(&rq);
    }
    Ok(NvfpEncodedParts {
        format: NvfpFormat::Nvfp8,
        rows,
        cols,
        qdata,
        bscale: None,
        rscale,
    })
}

/// Encodes row-major `xs [rows, cols]` into OCP E4M3FN + per-row `f32` scale (`NVFP8`)
/// using importance-weighted (`rms + |x|`, optionally scaled by `importance`) least-squares scale search.
///
/// Accepts any `cols > 0` (no multiple-of-8 requirement, so small low-rank rescue matrices such as `r = 12` can be compressed).
pub fn encode_nvfp8_rows(
    xs: &[f32],
    cols: usize,
    importance: Option<&[f32]>,
) -> Result<NvfpEncodedParts> {
    if cols == 0 || !xs.len().is_multiple_of(cols) {
        bail!("encode_nvfp8_rows: {} elements do not divide by cols={cols}", xs.len());
    }
    if let Some(imp) = importance {
        if imp.len() != cols {
            bail!("encode_nvfp8_rows: importance len {} != cols {cols}", imp.len());
        }
        if imp.iter().any(|v| !v.is_finite() || *v < 0.0) {
            bail!("encode_nvfp8_rows: importance contains negative or non-finite values");
        }
    }
    let rows = xs.len() / cols;
    const MULTS: [f32; 9] = [0.75, 0.80, 0.85, 0.90, 0.94, 0.97, 1.00, 1.03, 1.06];

    let row_results: Vec<(f32, Vec<u8>)> = xs
        .par_chunks_exact(cols)
        .map(|row| {
            let am = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            if !(am > 0.0) {
                return (1.0f32, vec![0u8; cols]);
            }
            let mut w = vec![0.0f32; cols];
            compute_importance(row, importance, &mut w);
            let s0 = am / 448.0;
            let mut best_err = f32::INFINITY;
            let mut best_s = s0;
            let mut best_q = vec![0u8; cols];
            let mut cand_q = vec![0u8; cols];

            for &m in &MULTS {
                let s_init = (s0 * m).max(1e-30);
                let mut num = 0.0f64;
                let mut den = 0.0f64;
                for j in 0..cols {
                    let c = f32_to_e4m3(row[j] / s_init);
                    cand_q[j] = c;
                    let qf = e4m3_to_f32(c) as f64;
                    let wj = w[j] as f64;
                    num += wj * (row[j] as f64) * qf;
                    den += wj * qf * qf;
                }
                let s_opt = if den > 0.0 {
                    ((num / den) as f32).max(1e-30)
                } else {
                    s_init
                };
                if !s_opt.is_finite() || s_opt <= 0.0 {
                    continue;
                }
                let mut err = 0.0f64;
                for j in 0..cols {
                    let c = f32_to_e4m3(row[j] / s_opt);
                    cand_q[j] = c;
                    let d = (row[j] - s_opt * e4m3_to_f32(c)) as f64;
                    err += (w[j] as f64) * d * d;
                }
                if (err as f32) < best_err {
                    best_err = err as f32;
                    best_s = s_opt;
                    best_q.copy_from_slice(&cand_q);
                }
            }
            (best_s, best_q)
        })
        .collect();

    let mut qdata = Vec::with_capacity(rows * cols);
    let mut rscale = Vec::with_capacity(rows);
    for (s, rq) in row_results {
        rscale.push(s);
        qdata.extend_from_slice(&rq);
    }
    Ok(NvfpEncodedParts {
        format: NvfpFormat::Nvfp8,
        rows,
        cols,
        qdata,
        bscale: None,
        rscale,
    })
}

/// Decodes raw planar NVFP8 (`qdata` `[rows, cols]`, `rscale` `[rows]`) into row-major `f32 [rows, cols]`.
pub fn decode_nvfp8_rows(
    qdata: &[u8],
    rscale: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    if qdata.len() != rows * cols || rscale.len() != rows {
        bail!(
            "decode_nvfp8_rows: shape mismatch qdata={} (expected {}), rscale={} (expected {})",
            qdata.len(),
            rows * cols,
            rscale.len(),
            rows
        );
    }
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let s = rscale[r];
        let src = &qdata[r * cols..(r + 1) * cols];
        let dst = &mut out[r * cols..(r + 1) * cols];
        for j in 0..cols {
            dst[j] = e4m3_to_f32(src[j]) * s;
        }
    }
    Ok(out)
}

/// Supported planar FP4 / FP8 linear weight formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NvfpFormat {
    /// 4-bit E2M1 elements (2 per byte, LSB first) + 16-element OCP E4M3FN block scales + per-row f32 global scale.
    Nvfp4,
    /// 8-bit OCP E4M3FN elements + per-row f32 scale.
    Nvfp8,
}

/// Byte offsets of a 256-byte-aligned single-buffer planar NVFP4 / NVFP8 weight matrix `[rows, cols]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvfpPlanarLayout {
    pub format: NvfpFormat,
    pub rows: usize,
    pub cols: usize,
    pub qdata_bytes: usize,
    pub bscale_off: usize,
    pub bscale_bytes: usize,
    pub rscale_off: usize,
    pub total_bytes: usize,
}

impl NvfpPlanarLayout {
    #[inline]
    pub const fn align256(x: usize) -> usize {
        x.div_ceil(256) * 256
    }

    pub fn nvfp4(rows: usize, cols: usize) -> Result<Self> {
        if !cols.is_multiple_of(16) {
            bail!("Nvfp4 requires cols ({cols}) divisible by 16");
        }
        let qdata_bytes = rows * (cols / 2);
        let bscale_off = Self::align256(qdata_bytes);
        let bscale_bytes = rows * (cols / 16);
        let rscale_off = Self::align256(bscale_off + bscale_bytes);
        Ok(Self {
            format: NvfpFormat::Nvfp4,
            rows,
            cols,
            qdata_bytes,
            bscale_off,
            bscale_bytes,
            rscale_off,
            total_bytes: rscale_off + rows * 4,
        })
    }

    pub fn nvfp8(rows: usize, cols: usize) -> Result<Self> {
        if !cols.is_multiple_of(8) {
            bail!("Nvfp8 requires cols ({cols}) divisible by 8");
        }
        let qdata_bytes = rows * cols;
        let bscale_off = Self::align256(qdata_bytes);
        let rscale_off = bscale_off;
        Ok(Self {
            format: NvfpFormat::Nvfp8,
            rows,
            cols,
            qdata_bytes,
            bscale_off,
            bscale_bytes: 0,
            rscale_off,
            total_bytes: rscale_off + rows * 4,
        })
    }

    pub fn new(format: NvfpFormat, rows: usize, cols: usize) -> Result<Self> {
        match format {
            NvfpFormat::Nvfp4 => Self::nvfp4(rows, cols),
            NvfpFormat::Nvfp8 => Self::nvfp8(rows, cols),
        }
    }
}

/// Planar quantized NVFP4 / NVFP8 weight matrix stored as a single 256B-aligned byte tensor on any device.
#[derive(Debug, Clone)]
pub struct NvfpWeight {
    pub layout: NvfpPlanarLayout,
    /// Single 1D `U8` tensor of length `layout.total_bytes` on the target device.
    data: Tensor,
}

impl NvfpWeight {
    pub fn format(&self) -> NvfpFormat {
        self.layout.format
    }

    pub fn rows(&self) -> usize {
        self.layout.rows
    }

    pub fn cols(&self) -> usize {
        self.layout.cols
    }

    pub fn device(&self) -> &Device {
        self.data.device()
    }

    pub fn storage_size_in_bytes(&self) -> usize {
        self.layout.total_bytes
    }

    /// Packs pre-quantized safetensors components (`weight_packed`, optional `weight_scale`,
    /// per-row or scalar `rscale`) into a single planar buffer without re-quantizing.
    pub fn from_safetensors_parts(
        qdata: &[u8],
        bscale: Option<&[u8]>,
        rscale: &[f32],
        rows: usize,
        cols: usize,
        format: NvfpFormat,
        device: &Device,
    ) -> Result<Self> {
        let layout = NvfpPlanarLayout::new(format, rows, cols)?;
        if qdata.len() != layout.qdata_bytes {
            bail!(
                "nvfp qdata length {} != expected {}",
                qdata.len(),
                layout.qdata_bytes
            );
        }
        let mut buf = vec![0u8; layout.total_bytes];
        buf[..layout.qdata_bytes].copy_from_slice(qdata);
        if layout.bscale_bytes > 0 {
            let bs = bscale.ok_or_else(|| crate::Error::Msg("nvfp4 requires bscale".into()))?;
            if bs.len() != layout.bscale_bytes {
                bail!(
                    "nvfp4 bscale length {} != expected {}",
                    bs.len(),
                    layout.bscale_bytes
                );
            }
            buf[layout.bscale_off..layout.bscale_off + layout.bscale_bytes].copy_from_slice(bs);
        }
        let rscale_dst = &mut buf[layout.rscale_off..layout.rscale_off + rows * 4];
        match rscale.len() {
            1 => {
                let bytes = rscale[0].to_le_bytes();
                for r in 0..rows {
                    rscale_dst[r * 4..(r + 1) * 4].copy_from_slice(&bytes);
                }
            }
            n if n == rows => {
                for (r, &s) in rscale.iter().enumerate() {
                    rscale_dst[r * 4..(r + 1) * 4].copy_from_slice(&s.to_le_bytes());
                }
            }
            n => bail!("nvfp rscale length {n} must be 1 or rows ({rows})"),
        }
        let data = Tensor::from_vec(buf, (layout.total_bytes,), device)?;
        Ok(Self { layout, data })
    }

    /// Loads an [`NvfpWeight`] directly from safetensors-loaded tensors (`weight_packed` /
    /// `weight`, optional `weight_scale` for NVFP4 16-element blocks, and per-row or scalar
    /// `weight_scale_2` / global scale).
    ///
    /// Accepts `weight_packed` as `[rows, cols/2]` (`Nvfp4`, U8) or `[rows, cols]` (`Nvfp8`,
    /// U8/F8E4M3), `weight_scale` as `[rows, cols/16]` (U8/F8E4M3) for NVFP4, and `rscale` as
    /// scalar / `[1]` / `[rows]` float tensor (`Q1-F01` / `Q1-O01`).
    pub fn from_safetensors_tensors(
        weight_packed: &Tensor,
        weight_scale: Option<&Tensor>,
        weight_scale_2: &Tensor,
        format: NvfpFormat,
        device: &Device,
    ) -> Result<Self> {
        let (rows, packed_cols) = weight_packed.dims2()?;
        let cols = match format {
            NvfpFormat::Nvfp4 => packed_cols * 2,
            NvfpFormat::Nvfp8 => packed_cols,
        };
        let qdata = match weight_packed.dtype() {
            DType::U8 => weight_packed
                .contiguous()?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<u8>()?,
            DType::F8E4M3 => weight_packed
                .contiguous()?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<float8::F8E4M3>()?
                .into_iter()
                .map(|v| v.to_bits())
                .collect(),
            dt => bail!("NvfpWeight::from_safetensors_tensors: unsupported qdata dtype {dt:?}"),
        };
        let bscale = match (format, weight_scale) {
            (NvfpFormat::Nvfp4, Some(bs)) => Some(match bs.dtype() {
                DType::U8 => bs
                    .contiguous()?
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<u8>()?,
                DType::F8E4M3 => bs
                    .contiguous()?
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<float8::F8E4M3>()?
                    .into_iter()
                    .map(|v| v.to_bits())
                    .collect(),
                dt => bail!("NvfpWeight::from_safetensors_tensors: unsupported bscale dtype {dt:?}"),
            }),
            (NvfpFormat::Nvfp4, None) => {
                bail!("NvfpWeight::from_safetensors_tensors: Nvfp4 requires weight_scale")
            }
            (NvfpFormat::Nvfp8, _) => None,
        };
        let rscale = weight_scale_2
            .contiguous()?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        Self::from_safetensors_parts(
            &qdata,
            bscale.as_deref(),
            &rscale,
            rows,
            cols,
            format,
            device,
        )
    }

    /// Quantizes a 2D weight tensor `[rows, cols]` into planar NVFP4 or NVFP8 on `tensor.device()`.
    pub fn quantize(tensor: &Tensor, format: NvfpFormat) -> Result<Self> {
        Self::quantize_onto(tensor, format, tensor.device())
    }

    /// Quantizes a 2D weight tensor `[rows, cols]` into planar NVFP4 or NVFP8 on `target_device`
    /// using importance-weighted (`rms + |x|` × optional `importance` column weights) least-squares scale search.
    pub fn quantize_with_importance(
        tensor: &Tensor,
        format: NvfpFormat,
        importance: Option<&[f32]>,
    ) -> Result<Self> {
        Self::quantize_with_importance_onto(tensor, format, importance, tensor.device())
    }

    /// Quantizes a 2D weight tensor `[rows, cols]` into planar NVFP4 or NVFP8 on `target_device`
    /// using importance-weighted (`rms + |x|` × optional `importance` column weights) least-squares scale search.
    pub fn quantize_with_importance_onto(
        tensor: &Tensor,
        format: NvfpFormat,
        importance: Option<&[f32]>,
        target_device: &Device,
    ) -> Result<Self> {
        let (_rows, cols) = tensor.dims2()?;
        let vals = tensor
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let parts = match format {
            NvfpFormat::Nvfp4 => encode_nvfp4_rows(&vals, cols, importance)?,
            NvfpFormat::Nvfp8 => encode_nvfp8_rows(&vals, cols, importance)?,
        };
        parts.to_weight(target_device)
    }

    /// Quantizes a 2D weight tensor `[rows, cols]` into planar NVFP4 or NVFP8 on `target_device`.
    pub fn quantize_onto(
        tensor: &Tensor,
        format: NvfpFormat,
        target_device: &Device,
    ) -> Result<Self> {
        let (rows, cols) = tensor.dims2()?;
        let layout = NvfpPlanarLayout::new(format, rows, cols)?;
        let vals = tensor.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let mut buf = vec![0u8; layout.total_bytes];

        match format {
            NvfpFormat::Nvfp4 => {
                let nblk = cols / 16;
                for r in 0..rows {
                    let row = &vals[r * cols..(r + 1) * cols];
                    let am = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let g = if am > 0.0 { am / 2688.0 } else { 1.0 };
                    let r_off = layout.rscale_off + r * 4;
                    buf[r_off..r_off + 4].copy_from_slice(&g.to_le_bytes());
                    for b in 0..nblk {
                        let sub = &row[b * 16..(b + 1) * 16];
                        let bm = sub.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                        let sb = f32_to_e4m3(bm / 6.0 / g);
                        buf[layout.bscale_off + r * nblk + b] = sb;
                        let eff = e4m3_to_f32(sb) * g;
                        let q_base = r * (cols / 2) + b * 8;
                        for pair in 0..8 {
                            let c0 = if eff > 0.0 { f32_to_fp4(sub[pair * 2] / eff) } else { 0 };
                            let c1 = if eff > 0.0 { f32_to_fp4(sub[pair * 2 + 1] / eff) } else { 0 };
                            buf[q_base + pair] = ((c0 & 0x0f) | ((c1 & 0x0f) << 4)) as u8;
                        }
                    }
                }
            }
            NvfpFormat::Nvfp8 => {
                for r in 0..rows {
                    let row = &vals[r * cols..(r + 1) * cols];
                    let am = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let s = if am > 0.0 { am / 448.0 } else { 1.0 };
                    let r_off = layout.rscale_off + r * 4;
                    buf[r_off..r_off + 4].copy_from_slice(&s.to_le_bytes());
                    let q_base = r * cols;
                    for (j, &v) in row.iter().enumerate() {
                        buf[q_base + j] = f32_to_e4m3(v / s);
                    }
                }
            }
        }
        let data = Tensor::from_vec(buf, (layout.total_bytes,), target_device)?;
        Ok(Self { layout, data })
    }

    /// Dequantizes the full planar matrix `[rows, cols]` to `dtype` (`F32` / `F16` / `BF16`).
    pub fn dequantize_to(&self, dtype: DType) -> Result<Tensor> {
        let rows = self.layout.rows;
        let cols = self.layout.cols;
        #[cfg(feature = "rocm")]
        if let Device::Rocm(dev) = self.data.device() {
            if let Some(sfx) = match dtype {
                DType::F32 => Some("f32"),
                DType::F16 => Some("f16"),
                DType::BF16 => Some("bf16"),
                _ => None,
            } {
                use crate::rocm_backend::kernels::Module;
                use crate::rocm_backend::utils::LaunchArgs;
                use crate::rocm_backend::RocmStorage;
                let (st, _) = self.data.storage_and_layout();
                if let crate::Storage::Rocm(rs) = &*st {
                    let base = rs.device_ptr();
                    let out = dev.alloc((rows * cols).max(1) * dtype.size_in_bytes())?;
                    if rows > 0 && cols > 0 {
                        let mut args = LaunchArgs::new();
                        let (fname, total_work) = match self.layout.format {
                            NvfpFormat::Nvfp4 => {
                                let bs_ptr = unsafe { base.add(self.layout.bscale_off) };
                                let rs_ptr = unsafe { base.add(self.layout.rscale_off) };
                                args.ptr(base)
                                    .ptr(bs_ptr)
                                    .ptr(rs_ptr)
                                    .ptr(out.as_mut_ptr())
                                    .u32(cols as u32)
                                    .u32(rows as u32);
                                (format!("w8a16_nvfp4_dq_{sfx}"), rows * (cols / 16))
                            }
                            NvfpFormat::Nvfp8 => {
                                let rs_ptr = unsafe { base.add(self.layout.rscale_off) };
                                args.ptr(base)
                                    .ptr(rs_ptr)
                                    .ptr(out.as_mut_ptr())
                                    .u32(cols as u32)
                                    .u32(rows as u32);
                                (format!("w8a16_nvfp8_dq_{sfx}"), rows * (cols / 8))
                            }
                        };
                        if let Ok(func) = dev.get_func(Module::W8A16, &fname) {
                            let block = 256u32;
                            let grid = total_work.div_ceil(block as usize).clamp(1, 65535) as u32;
                            dev.launch(func, (grid, 1, 1), (block, 1, 1), 0, &mut args)?;
                            let out_st = RocmStorage::new(out, dtype, dev.clone());
                            return Ok(crate::tensor::from_storage(
                                crate::Storage::Rocm(out_st),
                                (rows, cols),
                                crate::op::BackpropOp::none(),
                                false,
                            ));
                        }
                    }
                }
            }
        }

        #[cfg(feature = "cuda")]
        if let Device::Cuda(dev) = self.data.device() {
            if matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
                let (st, _) = self.data.storage_and_layout();
                if let crate::Storage::Cuda(cs) = &*st {
                    let data_slice = cs.as_cuda_slice::<u8>()?;
                    let out_st = super::w8a16::nvfp_dq(
                        dev,
                        data_slice,
                        self.layout.bscale_off,
                        self.layout.rscale_off,
                        self.layout.format == NvfpFormat::Nvfp4,
                        cols,
                        rows,
                        dtype,
                    )?;
                    return Ok(crate::tensor::from_storage(
                        crate::Storage::Cuda(out_st),
                        (rows, cols),
                        crate::op::BackpropOp::none(),
                        false,
                    ));
                }
            }
        }

        #[cfg(feature = "vulkan")]
        if let Device::Vulkan(dev) = self.data.device() {
            if matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
                && crate::vulkan_backend::decoder_ops::vk_fused_ready(dev)
            {
                let (st, _) = self.data.storage_and_layout();
                if let crate::Storage::Vulkan(vs) = &*st {
                    let out_st = crate::vulkan_backend::nvfp::dequantize(
                        dev,
                        vs,
                        self.layout.bscale_off,
                        self.layout.rscale_off,
                        self.layout.format == NvfpFormat::Nvfp4,
                        rows,
                        cols,
                        dtype,
                    )?;
                    return Ok(crate::tensor::from_storage(
                        crate::Storage::Vulkan(out_st),
                        (rows, cols),
                        crate::op::BackpropOp::none(),
                        false,
                    ));
                }
            }
        }

        // Portable CPU / fallback dequantization (bit-exact with GPU decoders).
        let raw = self.data.to_device(&Device::Cpu)?.to_vec1::<u8>()?;
        let mut out = vec![0.0f32; rows * cols];
        match self.layout.format {
            NvfpFormat::Nvfp4 => {
                let nblk = cols / 16;
                for r in 0..rows {
                    let ro = self.layout.rscale_off + r * 4;
                    let row_g = f32::from_le_bytes(raw[ro..ro + 4].try_into().unwrap());
                    for b in 0..nblk {
                        let sb = raw[self.layout.bscale_off + r * nblk + b];
                        let eff = e4m3_to_f32(sb) * row_g;
                        let q_base = r * (cols / 2) + b * 8;
                        let dst = &mut out[r * cols + b * 16..r * cols + (b + 1) * 16];
                        for pair in 0..8 {
                            let byte = raw[q_base + pair];
                            dst[pair * 2] = fp4_to_f32((byte & 0x0f) as u32) * eff;
                            dst[pair * 2 + 1] = fp4_to_f32((byte >> 4) as u32) * eff;
                        }
                    }
                }
            }
            NvfpFormat::Nvfp8 => {
                for r in 0..rows {
                    let ro = self.layout.rscale_off + r * 4;
                    let row_g = f32::from_le_bytes(raw[ro..ro + 4].try_into().unwrap());
                    let q_base = r * cols;
                    let dst = &mut out[r * cols..(r + 1) * cols];
                    for j in 0..cols {
                        dst[j] = e4m3_to_f32(raw[q_base + j]) * row_g;
                    }
                }
            }
        }
        let t = Tensor::from_vec(out, (rows, cols), self.data.device())?;
        if dtype == DType::F32 {
            Ok(t)
        } else {
            t.to_dtype(dtype)
        }
    }

    /// Exact weight-only forward `y = x · dequant(W)ᵀ` (zero activation quantization).
    /// Dispatches to fused GPU matvec (`w8a16_nvfp{4,8}_mv*`) for decode (`M <= 8`) on ROCm,
    /// and dequantized GEMM for prefill (`M > 8`) or CPU/Vulkan/CUDA fallback.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x_dims = x.dims();
        if x_dims.is_empty() {
            bail!("NvfpWeight::forward: rank-0 input");
        }
        let k = *x_dims.last().unwrap();
        if k != self.layout.cols {
            bail!(
                "NvfpWeight::forward: input last dim {k} != weight cols {}",
                self.layout.cols
            );
        }
        let mut out_dims = x_dims.to_vec();
        *out_dims.last_mut().unwrap() = self.layout.rows;
        let m = x.elem_count() / k.max(1);
        let in_dtype = x.dtype();

        #[cfg(feature = "rocm")]
        if let Device::Rocm(dev) = self.data.device() {
            if m > 0 && self.layout.rows > 0 {
                if let Some(sfx) = match in_dtype {
                    DType::F32 => Some("f32"),
                    DType::F16 => Some("f16"),
                    DType::BF16 => Some("bf16"),
                    _ => None,
                } {
                    use crate::rocm_backend::kernels::Module;
                    use crate::rocm_backend::utils::LaunchArgs;
                    use crate::rocm_backend::{GemmCall, GemmOutcome, RocmStorage};
                    use hip_runtime::blas::GemmType;
                    use std::ffi::c_void;
                    let esz = in_dtype.size_in_bytes();
                    let x_owned;
                    let x_ref = if x.is_contiguous()
                        && (x.layout().start_offset() * esz).is_multiple_of(16)
                    {
                        x
                    } else {
                        x_owned = x.force_contiguous()?;
                        &x_owned
                    };
                    let (wst, _) = self.data.storage_and_layout();
                    let (xst, xl) = x_ref.storage_and_layout();
                    if let (crate::Storage::Rocm(ws), crate::Storage::Rocm(xs)) = (&*wst, &*xst) {
                        let x_ptr = unsafe { xs.device_ptr().add(xl.start_offset() * esz) };
                        let base = ws.device_ptr();
                        let is_fp4 = self.layout.format == NvfpFormat::Nvfp4;
                        if m <= 8 {
                            let m_tag = if m == 1 { "1" } else { "8" };
                            let tasks = if is_fp4 { k / 16 } else { k / 8 };
                            let (wpr, rpb) = if m == 1 {
                                if tasks >= 512 {
                                    (4usize, 1usize)
                                } else if tasks >= 256 {
                                    (2usize, 2usize)
                                } else {
                                    (1usize, 4usize)
                                }
                            } else {
                                (1usize, 4usize)
                            };
                            let w_sfx = if wpr == 1 { "" } else if wpr == 2 { "_w2" } else { "_w4" };
                            let fname = match self.layout.format {
                                NvfpFormat::Nvfp4 => format!("w8a16_nvfp4_mv{m_tag}_{sfx}{w_sfx}"),
                                NvfpFormat::Nvfp8 => format!("w8a16_nvfp8_mv{m_tag}_{sfx}{w_sfx}"),
                            };
                            if let Ok(func) = dev.get_func(Module::W8A16, &fname) {
                                let out = dev.alloc(m * self.layout.rows * esz)?;
                                let mut args = LaunchArgs::new();
                                match self.layout.format {
                                    NvfpFormat::Nvfp4 => {
                                        let bs_ptr = unsafe { base.add(self.layout.bscale_off) };
                                        let rs_ptr = unsafe { base.add(self.layout.rscale_off) };
                                        args.ptr(base)
                                            .ptr(bs_ptr)
                                            .ptr(rs_ptr)
                                            .ptr(x_ptr)
                                            .ptr(out.as_mut_ptr())
                                            .u32(k as u32)
                                            .u32(self.layout.rows as u32)
                                            .u32(m as u32);
                                    }
                                    NvfpFormat::Nvfp8 => {
                                        let rs_ptr = unsafe { base.add(self.layout.rscale_off) };
                                        args.ptr(base)
                                            .ptr(rs_ptr)
                                            .ptr(x_ptr)
                                            .ptr(out.as_mut_ptr())
                                            .u32(k as u32)
                                            .u32(self.layout.rows as u32)
                                            .u32(m as u32);
                                    }
                                }
                                let grid_x = self.layout.rows.div_ceil(rpb) as u32;
                                dev.launch(
                                    func,
                                    (grid_x, 1, 1),
                                    (32, wpr as u32, rpb as u32),
                                    0,
                                    &mut args,
                                )?;
                                let out_st = RocmStorage::new(out, in_dtype, dev.clone());
                                return Ok(crate::tensor::from_storage(
                                    crate::Storage::Rocm(out_st),
                                    out_dims,
                                    crate::op::BackpropOp::none(),
                                    false,
                                ));
                            }
                        } else if m <= 16 {
                            let fname = match self.layout.format {
                                NvfpFormat::Nvfp4 => format!("w8a16_nvfp4_tile16_{sfx}"),
                                NvfpFormat::Nvfp8 => format!("w8a16_nvfp8_tile16_{sfx}"),
                            };
                            if let Ok(func) = dev.get_func(Module::W8A16, &fname) {
                                let out = dev.alloc(m * self.layout.rows * esz)?;
                                let mut args = LaunchArgs::new();
                                match self.layout.format {
                                    NvfpFormat::Nvfp4 => {
                                        let bs_ptr = unsafe { base.add(self.layout.bscale_off) };
                                        let rs_ptr = unsafe { base.add(self.layout.rscale_off) };
                                        args.ptr(base)
                                            .ptr(bs_ptr)
                                            .ptr(rs_ptr)
                                            .ptr(x_ptr)
                                            .ptr(out.as_mut_ptr())
                                            .u32(k as u32)
                                            .u32(self.layout.rows as u32)
                                            .u32(m as u32);
                                    }
                                    NvfpFormat::Nvfp8 => {
                                        let rs_ptr = unsafe { base.add(self.layout.rscale_off) };
                                        args.ptr(base)
                                            .ptr(rs_ptr)
                                            .ptr(x_ptr)
                                            .ptr(out.as_mut_ptr())
                                            .u32(k as u32)
                                            .u32(self.layout.rows as u32)
                                            .u32(m as u32);
                                    }
                                }
                                dev.launch(
                                    func,
                                    (self.layout.rows.div_ceil(4) as u32, m.div_ceil(16) as u32, 1),
                                    (32, 4, 1),
                                    0,
                                    &mut args,
                                )?;
                                let out_st = RocmStorage::new(out, in_dtype, dev.clone());
                                return Ok(crate::tensor::from_storage(
                                    crate::Storage::Rocm(out_st),
                                    out_dims,
                                    crate::op::BackpropOp::none(),
                                    false,
                                ));
                            }
                        }
                        if m > 8 {
                            // Prefill (M > 64 or tile16 fallback): 32 MiB tiled dequant into reusable workspace + GEMM
                            // so large weights never materialize a full `[N, K]` dense buffer (`Q1-O03`).
                            let dq_name = match self.layout.format {
                                NvfpFormat::Nvfp4 => format!("w8a16_nvfp4_dq_{sfx}"),
                                NvfpFormat::Nvfp8 => format!("w8a16_nvfp8_dq_{sfx}"),
                            };
                            if let Ok(dq_func) = dev.get_func(Module::W8A16, &dq_name) {
                                let n = self.layout.rows;
                                let tile_bytes: usize = 32 << 20;
                                let tile_n = (tile_bytes / (k * esz).max(1)).clamp(1, n);
                                let gemm_ty = match in_dtype {
                                    DType::F32 => GemmType::F32,
                                    DType::F16 => GemmType::F16,
                                    DType::BF16 => GemmType::BF16,
                                    _ => unreachable!(),
                                };
                                let out = dev.alloc(m * n * esz)?;
                                let tile_lease =
                                    dev.workspace_ensure("rocm_dq_tile", tile_n * k * esz)?;
                                let tile_ptr = tile_lease.as_mut_ptr();
                                let mut n0 = 0usize;
                                let mut ok = true;
                                while n0 < n {
                                    let tn = tile_n.min(n - n0);
                                    let mut args = LaunchArgs::new();
                                    let total_work = match self.layout.format {
                                        NvfpFormat::Nvfp4 => {
                                            let q_p = unsafe { base.add(n0 * (k / 2)) };
                                            let bs_p = unsafe {
                                                base.add(self.layout.bscale_off + n0 * (k / 16))
                                            };
                                            let rs_p =
                                                unsafe { base.add(self.layout.rscale_off + n0 * 4) };
                                            args.ptr(q_p)
                                                .ptr(bs_p)
                                                .ptr(rs_p)
                                                .ptr(tile_ptr)
                                                .u32(k as u32)
                                                .u32(tn as u32);
                                            tn * (k / 16)
                                        }
                                        NvfpFormat::Nvfp8 => {
                                            let q_p = unsafe { base.add(n0 * k) };
                                            let rs_p =
                                                unsafe { base.add(self.layout.rscale_off + n0 * 4) };
                                            args.ptr(q_p)
                                                .ptr(rs_p)
                                                .ptr(tile_ptr)
                                                .u32(k as u32)
                                                .u32(tn as u32);
                                            tn * (k / 8)
                                        }
                                    };
                                    let block = 256u32;
                                    let grid =
                                        total_work.div_ceil(block as usize).clamp(1, 65535) as u32;
                                    dev.launch(dq_func, (grid, 1, 1), (block, 1, 1), 0, &mut args)?;
                                    let c = unsafe { out.as_mut_ptr().add(n0 * esz) } as *mut c_void;
                                    let call = GemmCall {
                                        ty: gemm_ty,
                                        transa: true,
                                        transb: false,
                                        m: tn,
                                        n: m,
                                        k,
                                        a: tile_ptr as *const c_void,
                                        lda: k,
                                        stride_a: 0,
                                        b: x_ptr as *const c_void,
                                        ldb: k,
                                        stride_b: 0,
                                        c,
                                        ldc: n,
                                        stride_c: 0,
                                        batch: 1,
                                        batched: false,
                                    };
                                    match dev.gemm(&call)? {
                                        GemmOutcome::Done => {}
                                        GemmOutcome::Rocblas(_) => {
                                            if !matches!(dev.hip_gemm(&call)?, GemmOutcome::Done) {
                                                ok = false;
                                                break;
                                            }
                                        }
                                        GemmOutcome::NoKernel(_) => {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    n0 += tn;
                                }
                                drop(tile_lease);
                                if ok {
                                    let out_st = RocmStorage::new(out, in_dtype, dev.clone());
                                    return Ok(crate::tensor::from_storage(
                                        crate::Storage::Rocm(out_st),
                                        out_dims,
                                        crate::op::BackpropOp::none(),
                                        false,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }

        #[cfg(feature = "cuda")]
        if let Device::Cuda(dev) = self.data.device() {
            if m > 0
                && self.layout.rows > 0
                && matches!(in_dtype, DType::F32 | DType::F16 | DType::BF16)
            {
                let esz = in_dtype.size_in_bytes();
                let x_owned;
                let x_ref = if x.is_contiguous()
                    && (x.layout().start_offset() * esz).is_multiple_of(16)
                {
                    x
                } else {
                    x_owned = x.force_contiguous()?;
                    &x_owned
                };
                let (wst, _) = self.data.storage_and_layout();
                let (xst, xl) = x_ref.storage_and_layout();
                if let (crate::Storage::Cuda(ws), crate::Storage::Cuda(xs)) = (&*wst, &*xst) {
                    let data_slice = ws.as_cuda_slice::<u8>()?;
                    let is_fp4 = self.layout.format == NvfpFormat::Nvfp4;
                    let out_st = if m <= super::w8a16::MV_MAX_ROWS {
                        super::w8a16::nvfp_mv(
                            dev,
                            data_slice,
                            self.layout.bscale_off,
                            self.layout.rscale_off,
                            is_fp4,
                            k,
                            self.layout.rows,
                            xs,
                            xl.start_offset(),
                            m,
                        )?
                    } else if m <= super::w8a16::TILE16_MAX_ROWS {
                        super::w8a16::nvfp_tile16(
                            dev,
                            data_slice,
                            self.layout.bscale_off,
                            self.layout.rscale_off,
                            is_fp4,
                            k,
                            self.layout.rows,
                            xs,
                            xl.start_offset(),
                            m,
                        )?
                    } else if in_dtype == DType::F32
                        && super::w8a16::tensor_core_gemm_dtype(dev) != DType::F32
                    {
                        // Prefill (M > 64) with F32 activations on Tensor Core GPUs:
                        // cast activations once to BF16 (`sm_80+`) or F16 (`sm_75`), dequantize
                        // 32 MiB weight tiles into reusable workspace `"w8a16_dq_tile"`, and
                        // accumulate in F32 via cuBLAS (`W8A16` / `W4A16` Tensor Core path).
                        let tc_dt = super::w8a16::tensor_core_gemm_dtype(dev);
                        let x_tc = x_ref.to_dtype(tc_dt)?;
                        let (xtc_st, xtc_l) = x_tc.storage_and_layout();
                        let crate::Storage::Cuda(xtc_cs) = &*xtc_st else {
                            bail!("nvfp cuda: converted tensor not on CUDA");
                        };
                        let tile_rows = (super::w8a16::dequant_tile_bytes()
                            / (k * tc_dt.size_in_bytes()).max(1))
                        .clamp(1, self.layout.rows);
                        super::w8a16::gemm_tiles_f32_out_ws(
                            dev,
                            xtc_cs,
                            xtc_l.start_offset(),
                            m,
                            self.layout.rows,
                            k,
                            tile_rows,
                            |row0, nrows, dst_ptr| {
                                super::w8a16::nvfp_dq_rows_into_ptr(
                                    dev,
                                    data_slice,
                                    self.layout.bscale_off,
                                    self.layout.rscale_off,
                                    is_fp4,
                                    k,
                                    row0,
                                    nrows,
                                    tc_dt,
                                    dst_ptr,
                                )
                            },
                        )?
                    } else {
                        // Prefill (M > 64): 32 MiB workspace-backed tiled dequant + exact F32 cuBLAS GEMM.
                        let tile_rows = (super::w8a16::dequant_tile_bytes() / (k * esz).max(1))
                            .clamp(1, self.layout.rows);
                        super::w8a16::gemm_tiles_ws(
                            dev,
                            xs,
                            xl.start_offset(),
                            m,
                            self.layout.rows,
                            k,
                            tile_rows,
                            |row0, nrows, dst_ptr| {
                                super::w8a16::nvfp_dq_rows_into_ptr(
                                    dev,
                                    data_slice,
                                    self.layout.bscale_off,
                                    self.layout.rscale_off,
                                    is_fp4,
                                    k,
                                    row0,
                                    nrows,
                                    in_dtype,
                                    dst_ptr,
                                )
                            },
                        )?
                    };
                    return Ok(crate::tensor::from_storage(
                        crate::Storage::Cuda(out_st),
                        out_dims,
                        crate::op::BackpropOp::none(),
                        false,
                    ));
                }
            }
        }

        #[cfg(feature = "vulkan")]
        if let Device::Vulkan(dev) = self.data.device() {
            if m > 0
                && m <= 8
                && self.layout.rows > 0
                && matches!(in_dtype, DType::F32 | DType::F16 | DType::BF16)
                && crate::vulkan_backend::decoder_ops::vk_fused_ready(dev)
            {
                let x_c = x.contiguous()?;
                let (wst, _) = self.data.storage_and_layout();
                let (xst, xl) = x_c.storage_and_layout();
                if let (crate::Storage::Vulkan(ws), crate::Storage::Vulkan(xs)) = (&*wst, &*xst) {
                    let out_f32 = crate::vulkan_backend::nvfp::matvec_f32(
                        dev,
                        ws,
                        self.layout.bscale_off,
                        self.layout.rscale_off,
                        self.layout.format == NvfpFormat::Nvfp4,
                        self.layout.rows,
                        k,
                        xs,
                        xl.start_offset(),
                        m,
                    )?;
                    let t_f32 = crate::tensor::from_storage(
                        crate::Storage::Vulkan(out_f32),
                        out_dims,
                        crate::op::BackpropOp::none(),
                        false,
                    );
                    return if in_dtype == DType::F32 {
                        Ok(t_f32)
                    } else {
                        t_f32.to_dtype(in_dtype)
                    };
                }
            }
        }

        // Prefill / portable fallback: dequantize on device and multiply.
        let compute = if x.device().is_cpu() && in_dtype == DType::BF16 {
            DType::F32
        } else {
            in_dtype
        };
        let w = self.dequantize_to(compute)?;
        let x2 = x.to_dtype(compute)?.reshape((m, k))?;
        let y = x2.matmul(&w.t()?)?.reshape(out_dims)?;
        if y.dtype() == in_dtype {
            Ok(y)
        } else {
            y.to_dtype(in_dtype)
        }
    }

    /// Single-rounding fused dual-projection SwiGLU `y = silu(x @ self^T) * (x @ up^T)`.
    /// On CUDA & ROCm decode (`M <= 8`), executes a single kernel loading `x` once with zero
    /// intermediate `[M, 2*I]` HBM writes; falls back cleanly otherwise.
    pub fn fused_gate_up_silu(&self, up: &Self, x: &Tensor) -> Result<Tensor> {
        let x_dims = x.dims();
        if x_dims.is_empty() {
            bail!("NvfpWeight::fused_gate_up_silu: rank-0 input");
        }
        let k = *x_dims.last().unwrap();
        if k != self.layout.cols || self.layout.cols != up.layout.cols || self.layout.rows != up.layout.rows {
            bail!(
                "NvfpWeight::fused_gate_up_silu: incompatible shapes self=({}, {}), up=({}, {}), k={k}",
                self.layout.rows,
                self.layout.cols,
                up.layout.rows,
                up.layout.cols
            );
        }
        let mut out_dims = x_dims.to_vec();
        *out_dims.last_mut().unwrap() = self.layout.rows;
        let m = x.elem_count() / k.max(1);
        let in_dtype = x.dtype();
        let format_ok = self.layout.format == up.layout.format
            && self.data.device().same_device(x.device())
            && up.data.device().same_device(x.device())
            && m > 0
            && m <= 8
            && self.layout.rows > 0
            && matches!(in_dtype, DType::F32 | DType::F16 | DType::BF16);

        if format_ok {
            #[cfg(feature = "cuda")]
            if let Device::Cuda(dev) = self.data.device() {
                let esz = in_dtype.size_in_bytes();
                let x_owned;
                let x_ref = if x.is_contiguous()
                    && (x.layout().start_offset() * esz).is_multiple_of(16)
                {
                    x
                } else {
                    x_owned = x.force_contiguous()?;
                    &x_owned
                };
                let (gst, _) = self.data.storage_and_layout();
                let (ust, _) = up.data.storage_and_layout();
                let (xst, xl) = x_ref.storage_and_layout();
                if let (
                    crate::Storage::Cuda(gs),
                    crate::Storage::Cuda(us),
                    crate::Storage::Cuda(xs),
                ) = (&*gst, &*ust, &*xst)
                {
                    let g_slice = gs.as_cuda_slice::<u8>()?;
                    let u_slice = us.as_cuda_slice::<u8>()?;
                    let out_st = super::w8a16::nvfp_gate_up_silu_mv(
                        dev,
                        g_slice,
                        self.layout.bscale_off,
                        self.layout.rscale_off,
                        u_slice,
                        up.layout.bscale_off,
                        up.layout.rscale_off,
                        self.layout.format == NvfpFormat::Nvfp4,
                        k,
                        self.layout.rows,
                        xs,
                        xl.start_offset(),
                        m,
                    )?;
                    return Ok(crate::tensor::from_storage(
                        crate::Storage::Cuda(out_st),
                        out_dims,
                        crate::op::BackpropOp::none(),
                        false,
                    ));
                }
            }

            #[cfg(feature = "rocm")]
            if let Device::Rocm(dev) = self.data.device() {
                if let Some(sfx) = match in_dtype {
                    DType::F32 => Some("f32"),
                    DType::F16 => Some("f16"),
                    DType::BF16 => Some("bf16"),
                    _ => None,
                } {
                    use crate::rocm_backend::kernels::Module;
                    use crate::rocm_backend::utils::LaunchArgs;
                    use crate::rocm_backend::RocmStorage;
                    let m_tag = if m == 1 { "1" } else { "8" };
                    let fname = match self.layout.format {
                        NvfpFormat::Nvfp4 => format!("w8a16_nvfp4_gus{m_tag}_{sfx}"),
                        NvfpFormat::Nvfp8 => format!("w8a16_nvfp8_gus{m_tag}_{sfx}"),
                    };
                    if let Ok(func) = dev.get_func(Module::W8A16, &fname) {
                        let esz = in_dtype.size_in_bytes();
                        let x_owned;
                        let x_ref = if x.is_contiguous()
                            && (x.layout().start_offset() * esz).is_multiple_of(16)
                        {
                            x
                        } else {
                            x_owned = x.force_contiguous()?;
                            &x_owned
                        };
                        let (gst, _) = self.data.storage_and_layout();
                        let (ust, _) = up.data.storage_and_layout();
                        let (xst, xl) = x_ref.storage_and_layout();
                        if let (
                            crate::Storage::Rocm(gs),
                            crate::Storage::Rocm(us),
                            crate::Storage::Rocm(xs),
                        ) = (&*gst, &*ust, &*xst)
                        {
                            let gp = gs.device_ptr();
                            let up_p = us.device_ptr();
                            let xp = unsafe { xs.device_ptr().add(xl.start_offset() * esz) };
                            let out = dev.alloc(m * self.layout.rows * esz)?;
                            let mut args = LaunchArgs::new();
                            match self.layout.format {
                                NvfpFormat::Nvfp4 => {
                                    args.ptr(gp)
                                        .ptr(unsafe { gp.add(self.layout.bscale_off) })
                                        .ptr(unsafe { gp.add(self.layout.rscale_off) })
                                        .ptr(up_p)
                                        .ptr(unsafe { up_p.add(up.layout.bscale_off) })
                                        .ptr(unsafe { up_p.add(up.layout.rscale_off) });
                                }
                                NvfpFormat::Nvfp8 => {
                                    args.ptr(gp)
                                        .ptr(unsafe { gp.add(self.layout.rscale_off) })
                                        .ptr(up_p)
                                        .ptr(unsafe { up_p.add(up.layout.rscale_off) });
                                }
                            }
                            args.ptr(xp)
                                .ptr(out.as_mut_ptr())
                                .u32(k as u32)
                                .u32(self.layout.rows as u32)
                                .u32(m as u32);
                            dev.launch(
                                func,
                                (self.layout.rows.div_ceil(4) as u32, 1, 1),
                                (32, 4, 1),
                                0,
                                &mut args,
                            )?;
                            let out_st = RocmStorage::new(out, in_dtype, dev.clone());
                            return Ok(crate::tensor::from_storage(
                                crate::Storage::Rocm(out_st),
                                out_dims,
                                crate::op::BackpropOp::none(),
                                false,
                            ));
                        }
                    }
                }
            }
        }

        let g = self.forward(x)?;
        let u = up.forward(x)?;
        crate::decoder_ops::silu_mul(&g, &u)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvfp4_and_nvfp8_cpu_roundtrip_and_forward() -> Result<()> {
        let rows = 32;
        let cols = 64;
        let w_data: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.03)
            .collect();
        let x_data: Vec<f32> = (0..4 * cols)
            .map(|i| (((i * 19 + 5) % 53) as f32 - 26.0) * 0.05)
            .collect();
        let w = Tensor::from_vec(w_data, (rows, cols), &Device::Cpu)?;
        let x = Tensor::from_vec(x_data, (4, cols), &Device::Cpu)?;

        for (fmt, max_rel) in [(NvfpFormat::Nvfp4, 0.16f32), (NvfpFormat::Nvfp8, 0.02f32)] {
            let qw = NvfpWeight::quantize(&w, fmt)?;
            assert_eq!(qw.layout.bscale_off % 256, 0);
            assert_eq!(qw.layout.rscale_off % 256, 0);
            let dq = qw.dequantize_to(DType::F32)?;
            let y_q = qw.forward(&x)?;
            let y_ref = x.matmul(&dq.t()?)?;
            let diff = (&y_q - &y_ref)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(diff < 1e-5, "{fmt:?} forward vs dequant diff {diff}");

            let y_orig = x.matmul(&w.t()?)?;
            let rel = (&y_q - &y_orig)?.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt()
                / y_orig.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt().max(1e-6);
            assert!(rel < max_rel, "{fmt:?} relative error {rel} >= {max_rel}");
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn nvfp4_and_nvfp8_vulkan_native_matches_cpu() -> Result<()> {
        let Ok(dev) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let w = Tensor::randn(0f32, 0.5, (16, 64), &cpu)?;
        let x = Tensor::randn(0f32, 0.5, (2, 64), &cpu)?;
        for fmt in [NvfpFormat::Nvfp4, NvfpFormat::Nvfp8] {
            let qc = NvfpWeight::quantize(&w, fmt)?;
            let qv = NvfpWeight::quantize(&w.to_device(&dev)?, fmt)?;
            let dc = qc.dequantize_to(DType::F32)?;
            let dv = qv.dequantize_to(DType::F32)?.to_device(&cpu)?;
            let d_dq = (&dc - &dv)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(d_dq < 1e-6, "{fmt:?} vulkan dq diff {d_dq}");

            let yc = qc.forward(&x)?;
            let yv = qv.forward(&x.to_device(&dev)?)?.to_device(&cpu)?;
            let d_mv = (&yc - &yv)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(d_mv < 1e-4, "{fmt:?} vulkan mv diff {d_mv}");
        }
        Ok(())
    }

    #[test]
    fn nvfp_importance_and_unaligned_cols_roundtrip() -> Result<()> {
        // Test arbitrary cols=12 for NVFP8 (e.g. Bonsai low-rank rescue matrices).
        let (rows, cols) = (24usize, 12usize);
        let xs: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 29 + 7) % 83) as f32 - 41.0) * 0.02)
            .collect();
        let parts = encode_nvfp8_rows(&xs, cols, None)?;
        let back = decode_nvfp8_rows(&parts.qdata, &parts.rscale, rows, cols)?;
        let rel = |a: &[f32], b: &[f32]| -> f32 {
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (x, y) in a.iter().zip(b) {
                num += ((x - y) as f64).powi(2);
                den += (*y as f64).powi(2);
            }
            (num / den.max(1e-20)).sqrt() as f32
        };
        assert!(rel(&back, &xs) < 0.04);

        // Importance-weighted NVFP4 / NVFP8 (importance=None) vs naive absmax on outlier-heavy weights,
        // and column-weighted importance moving error away from high-importance columns.
        let (r2, c2) = (32usize, 128usize);
        let w_data: Vec<f32> = (0..r2 * c2)
            .map(|i| {
                let v = (((i * 41 + 3) % 97) as f32 - 48.0) * 0.015;
                if i % 64 == 0 { v * 8.0 } else { v }
            })
            .collect();
        let imp: Vec<f32> = (0..c2).map(|c| if c % 4 == 0 { 100.0 } else { 1.0 }).collect();
        let w = Tensor::from_vec(w_data.clone(), (r2, c2), &Device::Cpu)?;
        for fmt in [NvfpFormat::Nvfp4, NvfpFormat::Nvfp8] {
            let plain = NvfpWeight::quantize(&w, fmt)?.dequantize_to(DType::F32)?;
            let iw_unif = NvfpWeight::quantize_with_importance(&w, fmt, None)?
                .dequantize_to(DType::F32)?;
            let err_plain = (&plain - &w)?.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
            let err_unif = (&iw_unif - &w)?.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
            assert!(
                err_unif <= err_plain * 1.01,
                "{fmt:?}: uniform iw {err_unif} worse than absmax {err_plain}"
            );

            let iw_col = NvfpWeight::quantize_with_importance(&w, fmt, Some(&imp))?
                .dequantize_to(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let unif_vec = iw_unif.flatten_all()?.to_vec1::<f32>()?;
            let imp_err = |v: &[f32]| -> f64 {
                v.iter()
                    .zip(&w_data)
                    .enumerate()
                    .filter(|(idx, _)| (idx % c2) % 4 == 0)
                    .map(|(_, (a, b))| ((*a - *b) as f64).powi(2))
                    .sum::<f64>()
            };
            assert!(
                imp_err(&iw_col) <= imp_err(&unif_vec) * 1.01,
                "{fmt:?}: column-weighted importance did not protect important columns"
            );
        }
        Ok(())
    }

    #[test]
    fn gptq_correlated_gaussian_improves_output_mse() -> Result<()> {
        // Construct correlated activations X where col 2j and col 2j+1 are strongly correlated,
        // so GPTQ Cholesky column error feedback significantly lowers ||(W - W_q) X^T||.
        let (rows, cols, n_samples, block_dim) = (32usize, 128usize, 64usize, 64usize);
        let mut x_act = vec![0.0f32; n_samples * cols];
        for s in 0..n_samples {
            for b in 0..(cols / 2) {
                let z = ((((s * 73 + b * 17 + 5) % 199) as f32) - 99.0) * 0.05;
                let eps = ((((s * 13 + b * 31 + 9) % 41) as f32) - 20.0) * 0.002;
                x_act[s * cols + 2 * b] = z;
                x_act[s * cols + 2 * b + 1] = z + eps;
            }
        }
        let n_hb = cols / block_dim;
        let mut h_blocks = vec![0.0f32; n_hb * block_dim * block_dim];
        for b in 0..n_hb {
            let hb = &mut h_blocks[b * block_dim * block_dim..(b + 1) * block_dim * block_dim];
            for s in 0..n_samples {
                let xr = &x_act[s * cols + b * block_dim..s * cols + (b + 1) * block_dim];
                for i in 0..block_dim {
                    for j in 0..block_dim {
                        hb[i * block_dim + j] += xr[i] * xr[j];
                    }
                }
            }
        }
        let diag_imp: Vec<f32> = (0..cols)
            .map(|c| {
                let b = c / block_dim;
                let i = c % block_dim;
                h_blocks[b * block_dim * block_dim + i * block_dim + i]
            })
            .collect();
        let w_data: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.025)
            .collect();
        let x_t = Tensor::from_vec(x_act, (n_samples, cols), &Device::Cpu)?;
        let w_t = Tensor::from_vec(w_data.clone(), (rows, cols), &Device::Cpu)?;
        let y_ref = x_t.matmul(&w_t.t()?)?;

        let base4 = encode_nvfp4_rows(&w_data, cols, Some(&diag_imp))?.to_weight(&Device::Cpu)?;
        let gptq4 = encode_nvfp4_rows_gptq(&w_data, cols, block_dim, &h_blocks)?.to_weight(&Device::Cpu)?;
        let err_base4 = (&base4.forward(&x_t)? - &y_ref)?.sqr()?.sum_all()?.to_scalar::<f32>()?;
        let err_gptq4 = (&gptq4.forward(&x_t)? - &y_ref)?.sqr()?.sum_all()?.to_scalar::<f32>()?;
        assert!(
            err_gptq4 < err_base4 * 0.9,
            "NVFP4 GPTQ did not beat baseline significantly: gptq={err_gptq4} vs base={err_base4}"
        );

        let base8 = encode_nvfp8_rows(&w_data, cols, Some(&diag_imp))?.to_weight(&Device::Cpu)?;
        let gptq8 = encode_nvfp8_rows_gptq(&w_data, cols, block_dim, &h_blocks)?.to_weight(&Device::Cpu)?;
        let err_base8 = (&base8.forward(&x_t)? - &y_ref)?.sqr()?.sum_all()?.to_scalar::<f32>()?;
        let err_gptq8 = (&gptq8.forward(&x_t)? - &y_ref)?.sqr()?.sum_all()?.to_scalar::<f32>()?;
        assert!(
            err_gptq8 <= err_base8,
            "NVFP8 GPTQ worse than baseline: gptq={err_gptq8} vs base={err_base8}"
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn nvfp_cuda_forward_matches_cpu_across_m() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        assert!(dev.nvidia_gen().is_some());
        let cpu = Device::Cpu;
        for (rows, cols) in [(48usize, 128usize), (32usize, 4096usize)] {
            let w_data: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.03)
                .collect();
            let u_data: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 53 + 7) % 89) as f32 - 44.0) * 0.03)
                .collect();
            let w = Tensor::from_vec(w_data, (rows, cols), &cpu)?;
            let u = Tensor::from_vec(u_data, (rows, cols), &cpu)?;
            for fmt in [NvfpFormat::Nvfp4, NvfpFormat::Nvfp8] {
                let qc = NvfpWeight::quantize_with_importance_onto(&w, fmt, None, &cpu)?;
                let qg = NvfpWeight::quantize_with_importance_onto(&w, fmt, None, &dev)?;
                let uc = NvfpWeight::quantize_with_importance_onto(&u, fmt, None, &cpu)?;
                let ug = NvfpWeight::quantize_with_importance_onto(&u, fmt, None, &dev)?;
                for m in [1usize, 4usize, 16usize, 17usize, 64usize, 96usize] {
                    let x_data: Vec<f32> = (0..m * cols)
                        .map(|i| (((i * 19 + 5) % 53) as f32 - 26.0) * 0.05)
                        .collect();
                    let xc = Tensor::from_vec(x_data, (m, cols), &cpu)?;
                    let xg = xc.to_device(&dev)?;
                    let yc = qc.forward(&xc)?;
                    let yg = qg.forward(&xg)?.to_device(&cpu)?;
                    let num = (&yg - &yc)?.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
                    let den = yc.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt().max(1e-6);
                    let rel = num / den;
                    // M <= TILE16_MAX_ROWS (16) executes exact F32 matvec / tile16 (< 1e-4);
                    // M > 16 uses BF16 Tensor Core tile GEMM (< 1e-2).
                    let tol = if m > crate::quantized::w8a16::TILE16_MAX_ROWS {
                        1e-2
                    } else {
                        1e-4
                    };
                    assert!(rel < tol, "{fmt:?} ({rows}x{cols}) CUDA M={m} rel_err={rel} >= {tol}");

                    if m <= 8 {
                        let gc = crate::decoder_ops::silu_mul(&qc.forward(&xc)?, &uc.forward(&xc)?)?;
                        let gg = qg.fused_gate_up_silu(&ug, &xg)?.to_device(&cpu)?;
                        let gnum = (&gg - &gc)?.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
                        let gden = gc.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt().max(1e-6);
                        let grel = gnum / gden;
                        assert!(
                            grel < 1e-4,
                            "{fmt:?} ({rows}x{cols}) CUDA GUS M={m} rel_err={grel}"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
