//! Shared tile planner, NVRTC source generation, and CPU FP32 oracle for the fused `lm_head`
//! tile argmax + Mean-Centered Cauchy-Schwarz (CS) Guard kernels (`kernels/lm_head_argmax_impl.h`).

use super::sources::{strip_includes, ACCEL_COMMON_H};

pub const LM_HEAD_IMPL_H: &str = include_str!("../../kernels/lm_head_argmax_impl.h");

pub const LM_NT: u32 = 256;
pub const LM_DECODE_BN: u32 = 32;
pub const LM_PREFILL_BM: u32 = 32;
pub const LM_PREFILL_BN: u32 = 64;
pub const LM_PREFILL_BK: u32 = 32;

/// Stage-1 launch plan selected from `(M, V_valid)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage1Kind {
    Decode1,
    Decode8,
    Prefill,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stage1Plan {
    pub kind: Stage1Kind,
    pub grid: (u32, u32, u32),
    pub block: (u32, u32, u32),
    pub n_tiles: u32,
    pub smem_bytes: u32,
}

impl Stage1Plan {
    pub fn kernel_name(&self, dtype_sfx: &str) -> String {
        match self.kind {
            Stage1Kind::Decode1 => format!("lm_stage1_decode1_{dtype_sfx}"),
            Stage1Kind::Decode8 => format!("lm_stage1_decode8_{dtype_sfx}"),
            Stage1Kind::Prefill => format!("lm_stage1_prefill_{dtype_sfx}"),
        }
    }
}

/// Choose the Stage-1 tile kernel and launch configuration for `(m, v_valid)`.
pub fn plan_stage1(m: usize, v_valid: usize) -> Stage1Plan {
    if m <= 1 {
        let n_tiles = v_valid.div_ceil(LM_DECODE_BN as usize).max(1) as u32;
        let smem = (LM_NT * 4 + LM_DECODE_BN) * 4;
        Stage1Plan {
            kind: Stage1Kind::Decode1,
            grid: (n_tiles, 1, 1),
            block: (LM_NT, 1, 1),
            n_tiles,
            smem_bytes: smem,
        }
    } else if m <= 8 {
        let n_tiles = v_valid.div_ceil(LM_DECODE_BN as usize).max(1) as u32;
        let smem = (LM_NT * 4 + 8 * LM_DECODE_BN) * 4;
        Stage1Plan {
            kind: Stage1Kind::Decode8,
            grid: (n_tiles, 1, 1),
            block: (LM_NT, 1, 1),
            n_tiles,
            smem_bytes: smem,
        }
    } else {
        let n_tiles_n = v_valid.div_ceil(LM_PREFILL_BN as usize).max(1) as u32;
        let n_tiles_m = m.div_ceil(LM_PREFILL_BM as usize).max(1) as u32;
        let smem = (LM_PREFILL_BM * LM_PREFILL_BK + LM_PREFILL_BN * LM_PREFILL_BK) * 4;
        Stage1Plan {
            kind: Stage1Kind::Prefill,
            grid: (n_tiles_n, n_tiles_m, 1),
            block: (LM_NT, 1, 1),
            n_tiles: n_tiles_n,
            smem_bytes: smem,
        }
    }
}

/// Shared memory bytes for Stage 2 (`lm_stage2_reduce_cs_*`) and 1-Stage (`lm_logits_argmax_cs_*`).
pub fn stage2_smem_bytes() -> u32 {
    4 * LM_NT * 4 // [s_val][s_idx][s_xx][s_xm] = 4 KiB
}

/// Shared memory bytes for PR 1 Bank Top-2 Stage 1 (`lm_bank_top2_stage1_*`).
pub fn bank_top2_stage1_smem_bytes() -> u32 {
    (4 * LM_DECODE_BN + LM_NT) * 4 // tile_val[128] + red[256] = 1.5 KiB
}

/// Shared memory bytes for PR 1 Bank Top-2 Stage 2 and 1-Stage (`9 * 256 * 4 = 9 KiB`).
pub fn bank_top2_stage2_smem_bytes() -> u32 {
    9 * LM_NT * 4
}

/// Unpacked PR 1 Bank Top-2 + Chan-Welford + CS Guard statistics for one row (`7 * 4 = 28 B` on wire).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BankTop2Row {
    pub top1_id: u32,
    pub top1_val: f32,
    pub top2_id: u32,
    pub top2_val: f32,
    pub mean: f32,
    pub sd: f32,
    pub rescue_cold: bool,
}

#[inline]
pub fn pack_bank_top2_row(row: &BankTop2Row) -> [u32; 7] {
    [
        row.top1_id,
        row.top1_val.to_bits(),
        row.top2_id,
        row.top2_val.to_bits(),
        row.mean.to_bits(),
        row.sd.to_bits(),
        u32::from(row.rescue_cold),
    ]
}

pub fn unpack_bank_top2_u32(packed: &[u32]) -> crate::Result<Vec<BankTop2Row>> {
    if !packed.len().is_multiple_of(7) {
        crate::bail!(
            "unpack_bank_top2_u32: length {} is not a multiple of 7",
            packed.len()
        );
    }
    let m = packed.len() / 7;
    let mut out = Vec::with_capacity(m);
    for row in 0..m {
        let base = row * 7;
        out.push(BankTop2Row {
            top1_id: packed[base],
            top1_val: f32::from_bits(packed[base + 1]),
            top2_id: packed[base + 2],
            top2_val: f32::from_bits(packed[base + 3]),
            mean: f32::from_bits(packed[base + 4]),
            sd: f32::from_bits(packed[base + 5]),
            rescue_cold: packed[base + 6] != 0,
        });
    }
    Ok(out)
}

/// Complete NVRTC CUDA source of the `candle_lm_head_argmax` module.
pub fn lm_head_argmax_cuda_source() -> String {
    format!(
        "{}\n{}\n\
         LM_HEAD_DENSE_INSTANTIATE(f32, float)\n\
         LM_HEAD_DENSE_INSTANTIATE(f16, ax_f16)\n\
         LM_HEAD_DENSE_INSTANTIATE(bf16, ax_bf16)\n\
         LM_HEAD_LOGITS_INSTANTIATE(f32, float, f32, float)\n\
         LM_HEAD_LOGITS_INSTANTIATE(f16, ax_f16, f16, ax_f16)\n\
         LM_HEAD_LOGITS_INSTANTIATE(bf16, ax_bf16, bf16, ax_bf16)\n\
         LM_HEAD_LOGITS_INSTANTIATE(f32, float, f16, ax_f16)\n\
         LM_HEAD_LOGITS_INSTANTIATE(f32, float, bf16, ax_bf16)\n",
        strip_includes(ACCEL_COMMON_H),
        strip_includes(LM_HEAD_IMPL_H),
    )
}

#[inline]
pub fn better_argmax(v_cand: f32, i_cand: u32, v_curr: f32, i_curr: u32) -> bool {
    (v_cand > v_curr) || (v_cand == v_curr && i_cand < i_curr)
}

/// CPU FP32 oracle for 2-Stage dense `fused_linear_argmax_cs`.
/// Returns `(out_ids, out_vals, out_rescue)`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_fused_linear_argmax_cs_f32(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    core_ids: Option<&[u32]>,
    mu_rest: Option<&[f32]>,
    w_rest_bound: f32,
    b_rest_max: f32,
    check_cs: bool,
    m: usize,
    v_valid: usize,
    k: usize,
) -> (Vec<u32>, Vec<f32>, Vec<u8>) {
    let mut out_ids = vec![0u32; m];
    let mut out_vals = vec![f32::NEG_INFINITY; m];
    let mut out_rescue = vec![0u8; m];

    for row in 0..m {
        let xr = &x[row * k..(row + 1) * k];
        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = u32::MAX;
        for n in 0..v_valid {
            let wn = &w[n * k..(n + 1) * k];
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc = xr[kk].mul_add(wn[kk], acc);
            }
            if let Some(b) = bias {
                acc += b[n];
            }
            if better_argmax(acc, n as u32, best_v, best_i) {
                best_v = acc;
                best_i = n as u32;
            }
        }
        out_ids[row] = match core_ids {
            Some(c) if (best_i as usize) < c.len() => c[best_i as usize],
            _ => best_i,
        };
        out_vals[row] = best_v;
        if check_cs {
            let mut xx = 0.0f32;
            let mut xm = 0.0f32;
            for kk in 0..k {
                let hv = xr[kk];
                xx = hv.mul_add(hv, xx);
                if let Some(mu) = mu_rest {
                    xm = hv.mul_add(mu[kk], xm);
                }
            }
            let upper = xx.sqrt().mul_add(w_rest_bound, xm) + b_rest_max;
            out_rescue[row] = u8::from(best_v < upper);
        }
    }
    (out_ids, out_vals, out_rescue)
}

/// CPU FP32 oracle for 1-Stage `logits_argmax_cs`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_logits_argmax_cs_f32(
    sub_logits: &[f32],
    logits_row_stride: usize,
    core_ids: Option<&[u32]>,
    hidden: Option<&[f32]>,
    mu_rest: Option<&[f32]>,
    w_rest_bound: f32,
    b_rest_max: f32,
    check_cs: bool,
    m: usize,
    v_valid: usize,
    k: usize,
) -> (Vec<u32>, Vec<f32>, Vec<u8>) {
    let mut out_ids = vec![0u32; m];
    let mut out_vals = vec![f32::NEG_INFINITY; m];
    let mut out_rescue = vec![0u8; m];

    for row in 0..m {
        let lr = &sub_logits[row * logits_row_stride..row * logits_row_stride + v_valid];
        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = u32::MAX;
        for (j, &v) in lr.iter().enumerate() {
            if better_argmax(v, j as u32, best_v, best_i) {
                best_v = v;
                best_i = j as u32;
            }
        }
        out_ids[row] = match core_ids {
            Some(c) if (best_i as usize) < c.len() => c[best_i as usize],
            _ => best_i,
        };
        out_vals[row] = best_v;
        if check_cs {
            if let Some(h) = hidden {
                let hr = &h[row * k..(row + 1) * k];
                let mut xx = 0.0f32;
                let mut xm = 0.0f32;
                for kk in 0..k {
                    let hv = hr[kk];
                    xx = hv.mul_add(hv, xx);
                    if let Some(mu) = mu_rest {
                        xm = hv.mul_add(mu[kk], xm);
                    }
                }
                let upper = xx.sqrt().mul_add(w_rest_bound, xm) + b_rest_max;
                out_rescue[row] = u8::from(best_v < upper);
            }
        }
    }
    (out_ids, out_vals, out_rescue)
}

#[derive(Clone, Copy)]
struct CpuTop2Stats {
    v1: f32,
    i1: u32,
    v2: f32,
    i2: u32,
    mean: f64,
    m2: f64,
    cnt: usize,
}

impl CpuTop2Stats {
    fn empty() -> Self {
        Self {
            v1: f32::NEG_INFINITY,
            i1: u32::MAX,
            v2: f32::NEG_INFINITY,
            i2: u32::MAX,
            mean: 0.0,
            m2: 0.0,
            cnt: 0,
        }
    }

    fn push(&mut self, val: f32, idx: u32) {
        if better_argmax(val, idx, self.v1, self.i1) {
            self.v2 = self.v1;
            self.i2 = self.i1;
            self.v1 = val;
            self.i1 = idx;
        } else if idx != self.i1 && better_argmax(val, idx, self.v2, self.i2) {
            self.v2 = val;
            self.i2 = idx;
        }
        self.cnt += 1;
        let vf = val as f64;
        let delta = vf - self.mean;
        self.mean += delta / (self.cnt as f64);
        self.m2 += delta * (vf - self.mean);
    }

    fn finish(
        self,
        core_ids: Option<&[u32]>,
        upper: Option<f32>,
        guard_top2: bool,
    ) -> BankTop2Row {
        let remap = |idx: u32| match core_ids {
            Some(c) if (idx as usize) < c.len() => c[idx as usize],
            _ => idx,
        };
        let mean = if self.cnt > 0 { self.mean as f32 } else { 0.0 };
        let sd = if self.cnt > 0 {
            ((self.m2 / (self.cnt as f64)).max(0.0).sqrt()) as f32
        } else {
            0.0
        };
        let rescue_cold = match upper {
            Some(u) if self.cnt > 0 => {
                let cmp_v = if guard_top2 && self.cnt >= 2 {
                    self.v2
                } else {
                    self.v1
                };
                cmp_v < u
            }
            _ => false,
        };
        BankTop2Row {
            top1_id: remap(self.i1),
            top1_val: self.v1,
            top2_id: remap(self.i2),
            top2_val: self.v2,
            mean,
            sd,
            rescue_cold,
        }
    }
}

/// CPU FP32 oracle for PR 1 Mode A `fused_bank_top2_cs`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_fused_bank_top2_cs_f32(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    core_ids: Option<&[u32]>,
    mu_rest: Option<&[f32]>,
    w_rest_bound: f32,
    b_rest_max: f32,
    check_cs: bool,
    guard_top2: bool,
    m: usize,
    v_valid: usize,
    k: usize,
) -> Vec<BankTop2Row> {
    let mut rows = Vec::with_capacity(m);
    for row in 0..m {
        let xr = &x[row * k..(row + 1) * k];
        let mut st = CpuTop2Stats::empty();
        for n in 0..v_valid {
            let wn = &w[n * k..(n + 1) * k];
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc = xr[kk].mul_add(wn[kk], acc);
            }
            if let Some(b) = bias {
                acc += b[n];
            }
            st.push(acc, n as u32);
        }
        let upper = if check_cs {
            let mut xx = 0.0f32;
            let mut xm = 0.0f32;
            for kk in 0..k {
                let hv = xr[kk];
                xx = hv.mul_add(hv, xx);
                if let Some(mu) = mu_rest {
                    xm = hv.mul_add(mu[kk], xm);
                }
            }
            Some(xx.sqrt().mul_add(w_rest_bound, xm) + b_rest_max)
        } else {
            None
        };
        rows.push(st.finish(core_ids, upper, guard_top2));
    }
    rows
}

/// CPU FP32 oracle for PR 1 Mode B `logits_bank_top2_cs`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_logits_bank_top2_cs_f32(
    sub_logits: &[f32],
    logits_row_stride: usize,
    core_ids: Option<&[u32]>,
    hidden: Option<&[f32]>,
    mu_rest: Option<&[f32]>,
    w_rest_bound: f32,
    b_rest_max: f32,
    check_cs: bool,
    guard_top2: bool,
    m: usize,
    v_valid: usize,
    k: usize,
) -> Vec<BankTop2Row> {
    let mut rows = Vec::with_capacity(m);
    for row in 0..m {
        let lr = &sub_logits[row * logits_row_stride..row * logits_row_stride + v_valid];
        let mut st = CpuTop2Stats::empty();
        for (j, &v) in lr.iter().enumerate() {
            st.push(v, j as u32);
        }
        let upper = if check_cs {
            hidden.map(|h| {
                let hr = &h[row * k..(row + 1) * k];
                let mut xx = 0.0f32;
                let mut xm = 0.0f32;
                for kk in 0..k {
                    let hv = hr[kk];
                    xx = hv.mul_add(hv, xx);
                    if let Some(mu) = mu_rest {
                        xm = hv.mul_add(mu[kk], xm);
                    }
                }
                xx.sqrt().mul_add(w_rest_bound, xm) + b_rest_max
            })
        } else {
            None
        };
        rows.push(st.finish(core_ids, upper, guard_top2));
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_source_has_no_includes_and_matches_hip() {
        let src = lm_head_argmax_cuda_source();
        assert!(!src.contains("#include \""));
        assert!(!src.contains("#pragma once"));
        let hip = include_str!("../../kernels/lm_head_argmax.hip");
        for line in [
            "LM_HEAD_DENSE_INSTANTIATE(f32, float)",
            "LM_HEAD_DENSE_INSTANTIATE(f16, ax_f16)",
            "LM_HEAD_DENSE_INSTANTIATE(bf16, ax_bf16)",
            "LM_HEAD_LOGITS_INSTANTIATE(f32, float, f32, float)",
            "LM_HEAD_LOGITS_INSTANTIATE(f16, ax_f16, f16, ax_f16)",
            "LM_HEAD_LOGITS_INSTANTIATE(bf16, ax_bf16, bf16, ax_bf16)",
            "LM_HEAD_LOGITS_INSTANTIATE(f32, float, f16, ax_f16)",
            "LM_HEAD_LOGITS_INSTANTIATE(f32, float, bf16, ax_bf16)",
        ] {
            assert!(src.contains(line), "cuda source missing {line}");
            assert!(hip.contains(line), "lm_head_argmax.hip missing {line}");
        }
    }

    #[test]
    fn stage1_plan_switches_at_decode_and_prefill() {
        assert_eq!(plan_stage1(1, 151_936).kind, Stage1Kind::Decode1);
        assert_eq!(plan_stage1(8, 151_936).kind, Stage1Kind::Decode8);
        assert_eq!(plan_stage1(9, 151_936).kind, Stage1Kind::Prefill);
        assert_eq!(plan_stage1(64, 15_003).n_tiles, 15_003usize.div_ceil(64) as u32);
    }
}
