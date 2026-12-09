//! Fused attention and TurboQuant kernels on the ROCm backend (`kernels/flash_attn.hip`,
//! `kernels/turbo_quant.hip`). Planning and argument layout are shared with the CUDA backend
//! in `crate::accel`.

use super::kernels::Module;
use super::utils::LaunchArgs;
use super::RocmStorage;
use crate::accel::attention::{
    self as att, AttnGeometry, FaExtra, FaPlan, FlashAttnParams, PageTable, PagedKv, FA_THREADS,
    MAX_GRID_X,
};
use crate::accel::config::FlashAttnVersion;
use crate::accel::turbo::{
    tq_attn_group, tq_attn_kernel, tq_tile_launch, TqAttnArgs, TqRowArgs, TQ_THREADS,
};
use crate::{bail, DType, Result};

fn null() -> *const u8 {
    std::ptr::null()
}

/// RAII lease over the per-device `"fa_split_kv"` workspace for `(part_o, part_lse)`.
/// Keeps the workspace mutex locked until both the main kernel and combine kernel are queued.
struct SplitKvLease<'a> {
    _lease: super::device::WorkspaceLease<'a>,
    po: *const u8,
    pl: *const u8,
}

/// Ensures the per-device `"fa_split_kv"` workspace holds `(part_o, part_lse)` for `splits > 1`,
/// returning 256-byte aligned pointers with zero per-call HIP allocations.
fn split_kv_ptrs(
    dev: &super::RocmDevice,
    splits: usize,
    rows: usize,
    d: usize,
) -> Result<Option<SplitKvLease<'_>>> {
    if splits <= 1 || rows == 0 || d == 0 {
        return Ok(None);
    }
    let po_bytes = (splits * rows * d * 4).div_ceil(256) * 256;
    let pl_bytes = splits * rows * 4;
    let lease = dev.workspace_ensure("fa_split_kv", po_bytes + pl_bytes)?;
    let po = lease.as_ptr();
    let pl = unsafe { lease.as_ptr().add(po_bytes) };
    Ok(Some(SplitKvLease {
        _lease: lease,
        po,
        pl,
    }))
}

fn half_sfx(dtype: DType, op: &str) -> Result<&'static str> {
    match dtype {
        DType::F32 => Ok("f32"),
        DType::F16 => Ok("f16"),
        DType::BF16 => Ok("bf16"),
        d => bail!("{op}: unsupported dtype {d:?} on the ROCm backend"),
    }
}

fn grid_rows(n: usize) -> u32 {
    n.clamp(1, MAX_GRID_X) as u32
}

fn grid_elems(n: usize) -> u32 {
    n.div_ceil(TQ_THREADS).clamp(1, 1 << 20) as u32
}

/// Device addresses of the blocks of a paged call.
fn page_table(blocks: &[PagedKv<'_, RocmStorage>]) -> Result<PageTable> {
    let mut table = PageTable::default();
    for bl in blocks {
        table.push(
            bl.k.ptr_at(bl.k_offset) as usize as u64,
            bl.v.ptr_at(bl.v_offset) as usize as u64,
            bl.rows,
            bl.k_cap,
            bl.v_cap,
        )?;
    }
    Ok(table)
}

impl RocmStorage {
    /// Fused attention of `self` (queries) over `k` / `v` with the geometry computed from the
    /// layouts (`AttnGeometry::dense` / `varlen`). The output is contiguous in the query dtype.
    pub fn flash_attn(
        &self,
        k: &Self,
        v: &Self,
        geom: &AttnGeometry,
        p: &FlashAttnParams,
        extra: &FaExtra<'_, Self>,
    ) -> Result<Self> {
        if k.dtype != v.dtype {
            bail!(
                "flash-attn: k {:?} and v {:?} dtypes differ",
                k.dtype,
                v.dtype
            )
        }
        let prof = self.device.accel_profile();
        let plan = att::plan(geom, p, prof.max_shared_mem, prof.compute_units);
        // row plans may pack the query heads of a kv head (fa_rowg*, same results)
        let (name, grid, smem, splits) = match plan {
            FaPlan::Row { .. } => {
                let l =
                    att::row_launch(geom, p, prof.compute_units, self.dtype, k.dtype, false)?;
                (l.name, l.grid, l.shared_bytes, l.splits)
            }
            FaPlan::Tile { .. } => {
                let name = att::kernel_name(&plan, self.dtype, k.dtype)?;
                let (grid, smem, splits) = att::launch_dims(geom, &plan);
                (name, grid, smem, splits)
            }
        };
        let rows = geom.out_rows();
        let d = geom.d;
        let out = self.device.alloc(rows * d * self.esz())?;
        if rows == 0 || d == 0 {
            return Ok(Self::new(out, self.dtype, self.device.clone()));
        }
        let func = self.device.get_func(Module::FlashAttn, &name)?;
        let part = split_kv_ptrs(&self.device, splits, rows, d)?;
        let (alibi, alibi_bs) = match extra.alibi {
            Some((s, off, bs)) => (s.ptr_at(off), bs),
            None => (null(), 0),
        };
        let (cu_q, cu_k) = match extra.cu_seqlens {
            Some((sq, oq, sk, ok)) => (sq.ptr_at(oq), sk.ptr_at(ok)),
            None => (null(), null()),
        };
        let mut a = LaunchArgs::new();
        a.ptr(self.ptr_at(geom.q_offset))
            .ptr(k.ptr_at(geom.k_offset))
            .ptr(v.ptr_at(geom.v_offset))
            .ptr(out.as_ptr())
            .ptr(part.as_ref().map(|p| p.po).unwrap_or(null()))
            .ptr(part.as_ref().map(|p| p.pl).unwrap_or(null()))
            .ptr(alibi)
            .ptr(cu_q)
            .ptr(cu_k)
            .u32(geom.lq as u32)
            .u32(geom.lk as u32)
            .u32(geom.hq as u32)
            .u32(geom.hkv as u32)
            .u32(d as u32);
        for s in [geom.q_strides, geom.k_strides, geom.v_strides] {
            a.usize(s[0]).usize(s[1]).usize(s[2]);
        }
        a.f32(p.softmax_scale)
            .f32(p.softcap)
            .u32(p.window_left as u32)
            .u32(p.window_right as u32)
            .f32(p.k_descale)
            .f32(p.v_descale)
            .u32(splits as u32)
            .u32(alibi_bs as u32)
            .u32(geom.varlen as u32)
            .usize(rows);
        self.device
            .launch(func, grid, (FA_THREADS as u32, 1, 1), smem as u32, &mut a)?;
        if let Some(pt) = part {
            let sfx = half_sfx(self.dtype, "flash-attn")?;
            let (comb_name, comb_smem) = if p.deterministic {
                (format!("fa_combine_tree_{sfx}"), 128 * 4)
            } else {
                (format!("fa_combine_{sfx}"), splits * 4)
            };
            let comb = self.device.get_func(Module::FlashAttn, &comb_name)?;
            let mut a = LaunchArgs::new();
            a.ptr(pt.po)
                .ptr(pt.pl)
                .ptr(out.as_ptr())
                .usize(rows)
                .u32(d as u32)
                .u32(splits as u32);
            self.device.launch(
                comb,
                (grid_rows(rows), 1, 1),
                (FA_THREADS as u32, 1, 1),
                comb_smem as u32,
                &mut a,
            )?;
        }
        Ok(Self::new(out, self.dtype, self.device.clone()))
    }

    /// O(1) device block-table paged varlen FlashAttention on ROCm (zero D2H sync, zero Tensor::cat).
    /// Supports arbitrary page counts (no 128-page cap), optional `mm_prefix_ranges`, and `sink_logits`.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_paged_block_table(
        &self,
        q_off: usize,
        k_pool: &Self,
        k_off: usize,
        v_pool: &Self,
        v_off: usize,
        cu_q: &Self,
        cu_q_off: usize,
        cu_k: &Self,
        cu_k_off: usize,
        block_table: &Self,
        bt_off: usize,
        mm_prefix_ranges: Option<(&Self, usize)>,
        sink_logits: Option<(&Self, usize)>,
        batch: usize,
        total_q: usize,
        max_q: usize,
        hq: usize,
        hkv: usize,
        d: usize,
        page_size: usize,
        bt_stride: usize,
        p: &FlashAttnParams,
    ) -> Result<Self> {
        let sfx = half_sfx(self.dtype, "flash-attn-bt")?;
        if k_pool.dtype != self.dtype || v_pool.dtype != self.dtype {
            bail!(
                "flash-attn-bt: q/k/v dtypes must match ({:?}, {:?}, {:?})",
                self.dtype,
                k_pool.dtype,
                v_pool.dtype
            );
        }
        if d > att::FA_MAX_HEAD_DIM {
            bail!("flash-attn-bt: head dim {d} > {}", att::FA_MAX_HEAD_DIM);
        }
        let (dmax, br, bc) = att::tile_config(FlashAttnVersion::V2, d);
        let smem = att::tile_smem_bytes(d, br, bc);
        let out = self.device.alloc((total_q * hq * d).max(1) * self.esz())?;
        if batch > 0 && total_q > 0 && max_q > 0 && hq > 0 && d > 0 {
            let func = self
                .device
                .get_func(Module::FlashAttn, &format!("fa_bt_d{dmax}_{sfx}"))?;
            let (pfx_ptr, sink_ptr) = (
                mm_prefix_ranges.map(|(s, o)| s.ptr_at(o)).unwrap_or(null()),
                sink_logits.map(|(s, o)| s.ptr_at(o)).unwrap_or(null()),
            );
            let mut a = LaunchArgs::new();
            a.ptr(self.ptr_at(q_off))
                .ptr(k_pool.ptr_at(k_off))
                .ptr(v_pool.ptr_at(v_off))
                .ptr(out.as_ptr())
                .ptr(cu_q.ptr_at(cu_q_off))
                .ptr(cu_k.ptr_at(cu_k_off))
                .ptr(block_table.ptr_at(bt_off))
                .ptr(pfx_ptr)
                .ptr(sink_ptr)
                .u32(hq as u32)
                .u32(hkv as u32)
                .u32(d as u32)
                .u32(page_size as u32)
                .u32(bt_stride as u32)
                .f32(p.softmax_scale)
                .f32(p.softcap)
                .u32(p.window_left as u32)
                .u32(p.window_right as u32);
            let grid = (
                max_q.div_ceil(br).max(1) as u32,
                hq as u32,
                batch as u32,
            );
            self.device
                .launch(func, grid, (FA_THREADS as u32, 1, 1), smem as u32, &mut a)?;
        }
        Ok(Self::new(out, self.dtype, self.device.clone()))
    }

    /// Attention of `self` (queries, geometry from `AttnGeometry::paged`) over the K/V blocks of
    /// a paged cache without concatenating them (`fa_rowp_*` for decode, `fa2p_*`/`fa3p_*` for
    /// chunked prefill). Output contiguous in the query dtype.
    pub fn flash_attn_paged(
        &self,
        blocks: &[PagedKv<'_, Self>],
        geom: &AttnGeometry,
        p: &FlashAttnParams,
        extra: &FaExtra<'_, Self>,
    ) -> Result<Self> {
        let Some(first) = blocks.first() else {
            bail!("paged flash-attn: no blocks")
        };
        let kv_dtype = first.k.dtype;
        if blocks
            .iter()
            .any(|b| b.k.dtype != kv_dtype || b.v.dtype != kv_dtype)
        {
            bail!("paged flash-attn: every block needs the same k / v dtype")
        }
        if geom.varlen || extra.cu_seqlens.is_some() {
            bail!("paged flash-attn: varlen batches are not supported")
        }
        let table = page_table(blocks)?;
        if table.total_rows() != geom.lk {
            bail!(
                "paged flash-attn: blocks hold {} keys, geometry {}",
                table.total_rows(),
                geom.lk
            )
        }
        let prof = self.device.accel_profile();
        let plan = att::plan(geom, p, prof.max_shared_mem, prof.compute_units);
        let (name, grid, smem, splits) = match plan {
            FaPlan::Tile { .. } => {
                let name = att::paged_tile_kernel_name(&plan, self.dtype, kv_dtype)?;
                let (grid, smem, splits) = att::launch_dims(geom, &plan);
                (name, grid, smem, splits)
            }
            FaPlan::Row { .. } => {
                let l = att::row_launch(geom, p, prof.compute_units, self.dtype, kv_dtype, true)?;
                (l.name, l.grid, l.shared_bytes, l.splits)
            }
        };
        let rows = geom.out_rows();
        let d = geom.d;
        let out = self.device.alloc(rows * d * self.esz())?;
        if rows == 0 || d == 0 {
            return Ok(Self::new(out, self.dtype, self.device.clone()));
        }
        let func = self.device.get_func(Module::FlashAttn, &name)?;
        let part = split_kv_ptrs(&self.device, splits, rows, d)?;
        let (alibi, alibi_bs) = match extra.alibi {
            Some((s, off, bs)) => (s.ptr_at(off), bs),
            None => (null(), 0),
        };
        let mut a = LaunchArgs::new();
        a.ptr(self.ptr_at(geom.q_offset))
            .ptr(null())
            .ptr(null())
            .ptr(out.as_ptr())
            .ptr(part.as_ref().map(|p| p.po).unwrap_or(null()))
            .ptr(part.as_ref().map(|p| p.pl).unwrap_or(null()))
            .ptr(alibi)
            .ptr(null())
            .ptr(null())
            .u32(geom.lq as u32)
            .u32(geom.lk as u32)
            .u32(geom.hq as u32)
            .u32(geom.hkv as u32)
            .u32(d as u32);
        for s in [geom.q_strides, geom.k_strides, geom.v_strides] {
            a.usize(s[0]).usize(s[1]).usize(s[2]);
        }
        a.f32(p.softmax_scale)
            .f32(p.softcap)
            .u32(p.window_left as u32)
            .u32(p.window_right as u32)
            .f32(p.k_descale)
            .f32(p.v_descale)
            .u32(splits as u32)
            .u32(alibi_bs as u32)
            .u32(0)
            .usize(rows)
            .words(table.to_words());
        self.device
            .launch(func, grid, (FA_THREADS as u32, 1, 1), smem as u32, &mut a)?;
        if let Some(pt) = part {
            let sfx = half_sfx(self.dtype, "flash-attn")?;
            let (comb_name, comb_smem) = if p.deterministic {
                (format!("fa_combine_tree_{sfx}"), 128 * 4)
            } else {
                (format!("fa_combine_{sfx}"), splits * 4)
            };
            let comb = self.device.get_func(Module::FlashAttn, &comb_name)?;
            let mut a = LaunchArgs::new();
            a.ptr(pt.po)
                .ptr(pt.pl)
                .ptr(out.as_ptr())
                .usize(rows)
                .u32(d as u32)
                .u32(splits as u32);
            self.device.launch(
                comb,
                (grid_rows(rows), 1, 1),
                (FA_THREADS as u32, 1, 1),
                comb_smem as u32,
                &mut a,
            )?;
        }
        Ok(Self::new(out, self.dtype, self.device.clone()))
    }

    /// Packs `a.rows` contiguous rows starting at element `offset` of `self` (f32 / f16 / bf16)
    /// into U32 rows. `tab` holds the codebook table (32 f32) at element `tab_off`.
    pub fn tq_quantize(
        &self,
        offset: usize,
        tab: &Self,
        tab_off: usize,
        a: &TqRowArgs,
    ) -> Result<Self> {
        let sfx = half_sfx(self.dtype, "turbo-quant")?;
        let out = self.device.alloc(a.rows * a.row_words * 4)?;
        if a.rows > 0 {
            let func = self
                .device
                .get_func(Module::TurboQuant, &format!("tq_quant_{sfx}"))?;
            let mut l = LaunchArgs::new();
            l.ptr(self.ptr_at(offset))
                .ptr(out.as_ptr())
                .ptr(tab.ptr_at(tab_off))
                .usize(a.rows)
                .u32(a.dim as u32)
                .usize(a.dim)
                .u32(a.mode)
                .u32(a.code_bits)
                .u32(a.code_words as u32)
                .u32(a.aux_words as u32)
                .u32(a.row_words as u32);
            self.device.launch(
                func,
                (grid_rows(a.rows), 1, 1),
                (TQ_THREADS as u32, 1, 1),
                a.quant_smem_bytes() as u32,
                &mut l,
            )?;
        }
        Ok(Self::new(out, DType::U32, self.device.clone()))
    }

    /// Single-pass TurboProd quantization (codes + residual + QJL signs + rsc0/rsc1 in 1 launch).
    pub fn tq_quantize_prod_fused(
        &self,
        offset: usize,
        tab: &Self,
        tab_off: usize,
        s_mat: &Self,
        s_off: usize,
        a: &TqRowArgs,
    ) -> Result<Self> {
        let sfx = half_sfx(self.dtype, "turbo-quant")?;
        let out = self.device.alloc(a.rows * a.row_words * 4)?;
        if a.rows > 0 {
            let func = self
                .device
                .get_func(Module::TurboQuant, &format!("tq_quant_prod_{sfx}"))?;
            let mut l = LaunchArgs::new();
            l.ptr(self.ptr_at(offset))
                .ptr(tab.ptr_at(tab_off))
                .ptr(s_mat.ptr_at(s_off))
                .ptr(out.as_ptr())
                .usize(a.rows)
                .u32(a.dim as u32)
                .usize(a.dim)
                .u32(a.code_bits)
                .u32(a.code_words as u32)
                .u32(a.row_words as u32);
            let smem = (2 * a.dim + TQ_THREADS) * 4;
            self.device.launch(
                func,
                (grid_rows(a.rows), 1, 1),
                (TQ_THREADS as u32, 1, 1),
                smem as u32,
                &mut l,
            )?;
        }
        Ok(Self::new(out, DType::U32, self.device.clone()))
    }

    /// On-chip O(d log d) Fast Walsh-Hadamard Transform (`rows x dim` -> F32 `rows x dim`).
    pub fn tq_fwht(
        &self,
        offset: usize,
        sign_bits: &Self,
        sign_off: usize,
        rows: usize,
        dim: usize,
        forward: bool,
    ) -> Result<Self> {
        let sfx = half_sfx(self.dtype, "tq_fwht")?;
        let out = self.device.alloc(rows * dim * 4)?;
        if rows > 0 && dim > 0 {
            let func = self
                .device
                .get_func(Module::TurboQuant, &format!("tq_fwht_{sfx}"))?;
            let inv_sqrt_d = 1.0f32 / (dim as f32).sqrt();
            let mut l = LaunchArgs::new();
            l.ptr(self.ptr_at(offset))
                .ptr(out.as_ptr())
                .ptr(sign_bits.ptr_at(sign_off))
                .usize(rows)
                .u32(dim as u32)
                .usize(dim)
                .f32(inv_sqrt_d)
                .u32(u32::from(forward));
            self.device.launch(
                func,
                (grid_rows(rows), 1, 1),
                (TQ_THREADS as u32, 1, 1),
                (dim * 4) as u32,
                &mut l,
            )?;
        }
        Ok(Self::new(out, DType::F32, self.device.clone()))
    }

    /// Single-pass zero-HBM-roundtrip FWHT + Quantize on ROCm.
    pub fn tq_fwht_quant_fused(
        &self,
        offset: usize,
        tab: &Self,
        tab_off: usize,
        sign_bits: &Self,
        sign_off: usize,
        a: &TqRowArgs,
    ) -> Result<Self> {
        let sfx = half_sfx(self.dtype, "tq_fwht_quant")?;
        let out = self.device.alloc(a.rows * a.row_words * 4)?;
        if a.rows > 0 && a.dim > 0 {
            let func = self
                .device
                .get_func(Module::TurboQuant, &format!("tq_fwht_quant_{sfx}"))?;
            let inv_sqrt_d = 1.0f32 / (a.dim as f32).sqrt();
            let mut l = LaunchArgs::new();
            l.ptr(self.ptr_at(offset))
                .ptr(out.as_ptr())
                .ptr(tab.ptr_at(tab_off))
                .ptr(sign_bits.ptr_at(sign_off))
                .usize(a.rows)
                .u32(a.dim as u32)
                .usize(a.dim)
                .f32(inv_sqrt_d)
                .u32(a.mode)
                .u32(a.code_bits)
                .u32(a.code_words as u32)
                .u32(a.aux_words as u32)
                .u32(a.row_words as u32);
            self.device.launch(
                func,
                (grid_rows(a.rows), 1, 1),
                (TQ_THREADS as u32, 1, 1),
                a.quant_smem_bytes() as u32,
                &mut l,
            )?;
        }
        Ok(Self::new(out, DType::U32, self.device.clone()))
    }

    /// Single-pass zero-HBM-roundtrip FWHT + TurboProd (codebook + QJL signs) on ROCm.
    #[allow(clippy::too_many_arguments)]
    pub fn tq_fwht_quant_prod_fused(
        &self,
        offset: usize,
        tab: &Self,
        tab_off: usize,
        s_mat: &Self,
        s_off: usize,
        sign_bits: &Self,
        sign_off: usize,
        a: &TqRowArgs,
    ) -> Result<Self> {
        let sfx = half_sfx(self.dtype, "tq_fwht_quant_prod")?;
        let out = self.device.alloc(a.rows * a.row_words * 4)?;
        if a.rows > 0 && a.dim > 0 {
            let func = self
                .device
                .get_func(Module::TurboQuant, &format!("tq_fwht_quant_prod_{sfx}"))?;
            let inv_sqrt_d = 1.0f32 / (a.dim as f32).sqrt();
            let mut l = LaunchArgs::new();
            l.ptr(self.ptr_at(offset))
                .ptr(tab.ptr_at(tab_off))
                .ptr(s_mat.ptr_at(s_off))
                .ptr(sign_bits.ptr_at(sign_off))
                .ptr(out.as_ptr())
                .usize(a.rows)
                .u32(a.dim as u32)
                .usize(a.dim)
                .f32(inv_sqrt_d)
                .u32(a.code_bits)
                .u32(a.code_words as u32)
                .u32(a.row_words as u32);
            let smem = (2 * a.dim + TQ_THREADS) * 4;
            self.device.launch(
                func,
                (grid_rows(a.rows), 1, 1),
                (TQ_THREADS as u32, 1, 1),
                smem as u32,
                &mut l,
            )?;
        }
        Ok(Self::new(out, DType::U32, self.device.clone()))
    }

    /// Residual of the unit vectors to their codebook values (TurboQuant prod), F32 rows.
    pub fn tq_residual(
        &self,
        offset: usize,
        data: &Self,
        data_off: usize,
        tab: &Self,
        tab_off: usize,
        a: &TqRowArgs,
    ) -> Result<Self> {
        let sfx = half_sfx(self.dtype, "turbo-quant")?;
        let n = a.rows * a.dim;
        let out = self.device.alloc(n * 4)?;
        if n > 0 {
            let func = self
                .device
                .get_func(Module::TurboQuant, &format!("tq_resid_{sfx}"))?;
            let mut l = LaunchArgs::new();
            l.ptr(self.ptr_at(offset))
                .ptr(data.ptr_at(data_off))
                .ptr(tab.ptr_at(tab_off))
                .ptr(out.as_ptr())
                .usize(a.rows)
                .u32(a.dim as u32)
                .usize(a.dim)
                .u32(a.code_bits)
                .u32(a.row_words as u32)
                .u32(a.rsc_offset() as u32);
            self.device.launch(
                func,
                (grid_elems(n), 1, 1),
                (TQ_THREADS as u32, 1, 1),
                0,
                &mut l,
            )?;
        }
        Ok(Self::new(out, DType::F32, self.device.clone()))
    }

    /// Copy of the packed rows `self` with the QJL sign bits of `proj` and the residual norms.
    #[allow(clippy::too_many_arguments)]
    pub fn tq_signs(
        &self,
        data_off: usize,
        proj: &Self,
        proj_off: usize,
        resid: &Self,
        resid_off: usize,
        a: &TqRowArgs,
    ) -> Result<Self> {
        let out = self.device.alloc(a.rows * a.row_words * 4)?;
        if a.rows > 0 {
            let func = self.device.get_func(Module::TurboQuant, "tq_signs")?;
            let mut l = LaunchArgs::new();
            l.ptr(self.ptr_at(data_off))
                .ptr(proj.ptr_at(proj_off))
                .ptr(resid.ptr_at(resid_off))
                .ptr(out.as_ptr())
                .usize(a.rows)
                .u32(a.dim as u32)
                .u32(a.code_words as u32)
                .u32(a.row_words as u32);
            self.device.launch(
                func,
                (grid_rows(a.rows), 1, 1),
                (TQ_THREADS as u32, 1, 1),
                (TQ_THREADS * 4) as u32,
                &mut l,
            )?;
        }
        Ok(Self::new(out, DType::U32, self.device.clone()))
    }

    /// Dequantizes packed rows (rotated domain) into F32 `rows * dim` values, followed by the
    /// QJL coefficients when `with_qjl`.
    pub fn tq_dequantize(
        &self,
        data_off: usize,
        tab: &Self,
        tab_off: usize,
        a: &TqRowArgs,
        with_qjl: bool,
    ) -> Result<Self> {
        let n = a.rows * a.dim;
        let parts = if with_qjl { 2 } else { 1 };
        let out = self.device.alloc(parts * n * 4)?;
        if n > 0 {
            let func = self.device.get_func(Module::TurboQuant, "tq_dequant")?;
            let zs = if with_qjl {
                unsafe { out.as_ptr().add(n * 4) }
            } else {
                null()
            };
            let mut l = LaunchArgs::new();
            l.ptr(self.ptr_at(data_off))
                .ptr(tab.ptr_at(tab_off))
                .ptr(out.as_ptr())
                .ptr(zs)
                .usize(a.rows)
                .u32(a.dim as u32)
                .u32(a.mode)
                .u32(a.code_bits)
                .u32(a.code_words as u32)
                .u32(a.row_words as u32)
                .u32(a.rsc_offset() as u32);
            self.device.launch(
                func,
                (grid_elems(n), 1, 1),
                (TQ_THREADS as u32, 1, 1),
                0,
                &mut l,
            )?;
        }
        Ok(Self::new(out, DType::F32, self.device.clone()))
    }

    /// Attention of the rotated query rows `self` (F32) over packed K/V rows. Output: F32
    /// `(b, hq, lq, d)` in the rotated domain. FP8 K and V rows run the specialized kernel
    /// (bit-identical results).
    #[allow(clippy::too_many_arguments)]
    pub fn tq_attention(
        &self,
        kd: &Self,
        vd: &Self,
        tab: &Self,
        tab_off: usize,
        alibi: Option<(&Self, usize)>,
        a: &TqAttnArgs,
    ) -> Result<Self> {
        self.tq_attention_impl(Some((kd, vd)), None, tab, tab_off, alibi, a)
    }

    /// [`Self::tq_attention`] over the packed K/V rows of paged `blocks` (in order, `a.lk` keys in
    /// total; `a.k_strides[2]` / `a.v_strides[2]` are the row strides in words), without
    /// concatenating them.
    pub fn tq_attention_paged(
        &self,
        blocks: &[PagedKv<'_, Self>],
        tab: &Self,
        tab_off: usize,
        alibi: Option<(&Self, usize)>,
        a: &TqAttnArgs,
    ) -> Result<Self> {
        if blocks.is_empty() {
            bail!("paged turbo-quant attention: no blocks")
        }
        let table = page_table(blocks)?;
        if table.total_rows() != a.lk {
            bail!(
                "paged turbo-quant attention: blocks hold {} keys, args {}",
                table.total_rows(),
                a.lk
            )
        }
        self.tq_attention_impl(None, Some(&table), tab, tab_off, alibi, a)
    }

    #[allow(clippy::too_many_arguments)]
    fn tq_attention_impl(
        &self,
        dense: Option<(&Self, &Self)>,
        table: Option<&PageTable>,
        tab: &Self,
        tab_off: usize,
        alibi: Option<(&Self, usize)>,
        a: &TqAttnArgs,
    ) -> Result<Self> {
        if self.dtype != DType::F32 {
            bail!(
                "turbo-quant attention: queries must be f32, got {:?}",
                self.dtype
            )
        }
        let rows = a.out_rows();
        let d = a.d;
        let out = self.device.alloc(rows * d * 4)?;
        if rows == 0 || d == 0 {
            return Ok(Self::new(out, DType::F32, self.device.clone()));
        }
        let prof = self.device.accel_profile();
        let (k_p, v_p) = match dense {
            Some((kd, vd)) => (kd.ptr_at(a.k_offset), vd.ptr_at(a.v_offset)),
            None => (null(), null()),
        };
        let tile_plan = if a.splits <= 1 {
            let version = crate::accel::config()
                .flash_attn
                .version
                .unwrap_or(prof.flash_attn_version);
            tq_tile_launch(a, version, prof.max_shared_mem, table.is_some())
        } else {
            None
        };
        if let Some((tname, br, _bc, tsmem)) = tile_plan {
            if let Ok(func) = self.device.get_func(Module::TurboQuant, &tname) {
                let mut l = LaunchArgs::new();
                l.ptr(self.ptr_at(a.q_offset))
                    .ptr(k_p)
                    .ptr(v_p)
                    .ptr(tab.ptr_at(tab_off))
                    .ptr(alibi.map(|(s, o)| s.ptr_at(o)).unwrap_or(null()))
                    .ptr(out.as_ptr())
                    .ptr(null())
                    .ptr(null())
                    .u32(a.lq as u32)
                    .u32(a.lk as u32)
                    .u32(a.hq as u32)
                    .u32(a.hkv as u32)
                    .u32(d as u32)
                    .usize(a.q_strides[0])
                    .usize(a.q_strides[1])
                    .usize(a.q_strides[2])
                    .usize(a.k_strides[0])
                    .usize(a.k_strides[1])
                    .usize(a.k_strides[2])
                    .usize(a.v_strides[0])
                    .usize(a.v_strides[1])
                    .usize(a.v_strides[2])
                    .u32(a.k.mode)
                    .u32(a.k.code_bits)
                    .u32(a.k.code_words as u32)
                    .u32(a.k.rsc_offset as u32)
                    .u32(a.v.mode)
                    .u32(a.v.code_bits)
                    .u32(a.v.code_words as u32)
                    .u32(a.v.rsc_offset as u32)
                    .f32(a.scale)
                    .f32(a.softcap)
                    .u32(a.window_left as u32)
                    .u32(a.window_right as u32)
                    .u32(1)
                    .u32(a.alibi_bstride as u32)
                    .usize(rows);
                if let Some(t) = table {
                    l.words(t.to_words());
                }
                let grid = (
                    a.lq.div_ceil(br).clamp(1, MAX_GRID_X) as u32,
                    a.hq as u32,
                    a.b as u32,
                );
                self.device.launch(
                    func,
                    grid,
                    (TQ_THREADS as u32, 1, 1),
                    tsmem as u32,
                    &mut l,
                )?;
                return Ok(Self::new(out, DType::F32, self.device.clone()));
            }
        }
        let splits = a.splits.max(1);
        let group = tq_attn_group(a.hq, a.hkv);
        let name = tq_attn_kernel(&a.k, &a.v, table.is_some(), group);
        let func = self.device.get_func(Module::TurboQuant, &name)?;
        let part = split_kv_ptrs(&self.device, splits, rows, d)?;
        let mut l = LaunchArgs::new();
        l.ptr(self.ptr_at(a.q_offset))
            .ptr(k_p)
            .ptr(v_p)
            .ptr(tab.ptr_at(tab_off))
            .ptr(alibi.map(|(s, o)| s.ptr_at(o)).unwrap_or(null()))
            .ptr(out.as_ptr())
            .ptr(part.as_ref().map(|p| p.po).unwrap_or(null()))
            .ptr(part.as_ref().map(|p| p.pl).unwrap_or(null()))
            .u32(a.lq as u32)
            .u32(a.lk as u32)
            .u32(a.hq as u32)
            .u32(a.hkv as u32)
            .u32(d as u32)
            .usize(a.q_strides[0])
            .usize(a.q_strides[1])
            .usize(a.q_strides[2])
            .usize(a.k_strides[0])
            .usize(a.k_strides[1])
            .usize(a.k_strides[2])
            .usize(a.v_strides[0])
            .usize(a.v_strides[1])
            .usize(a.v_strides[2])
            .u32(a.k.mode)
            .u32(a.k.code_bits)
            .u32(a.k.code_words as u32)
            .u32(a.k.rsc_offset as u32)
            .u32(a.v.mode)
            .u32(a.v.code_bits)
            .u32(a.v.code_words as u32)
            .u32(a.v.rsc_offset as u32)
            .f32(a.scale)
            .f32(a.softcap)
            .u32(a.window_left as u32)
            .u32(a.window_right as u32)
            .u32(splits as u32)
            .u32(a.alibi_bstride as u32)
            .usize(rows);
        if let Some(t) = table {
            l.words(t.to_words());
        }
        let grid = (
            (a.lq * a.hq / group).clamp(1, MAX_GRID_X) as u32,
            splits as u32,
            a.b as u32,
        );
        self.device.launch(
            func,
            grid,
            (TQ_THREADS as u32, 1, 1),
            a.smem_bytes_for(group) as u32,
            &mut l,
        )?;
        if let Some(p) = part {
            let comb = self.device.get_func(Module::TurboQuant, "tq_combine")?;
            let mut l = LaunchArgs::new();
            l.ptr(p.po)
                .ptr(p.pl)
                .ptr(out.as_ptr())
                .usize(rows)
                .u32(d as u32)
                .u32(splits as u32);
            self.device.launch(
                comb,
                (grid_rows(rows), 1, 1),
                (TQ_THREADS as u32, 1, 1),
                (splits * 4) as u32,
                &mut l,
            )?;
        }
        Ok(Self::new(out, DType::F32, self.device.clone()))
    }

    /// K4: FlashMask-3 4-Vector 8-Int Tile-Skip + `kv_log_mass` Forward + LSE Export on ROCm.
    /// Contiguous `[B, L, H, D]` layout (`D <= 128`); returns `(output, lse [B, Lq, Hq])`.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_flashmask_fwd(
        &self,
        k: &Self,
        v: &Self,
        lts: Option<&Self>,
        lte: Option<&Self>,
        uts: Option<&Self>,
        ute: Option<&Self>,
        tile_bounds: Option<&Self>,
        kv_log_mass: Option<&Self>,
        b: usize,
        lq: usize,
        lk: usize,
        hq: usize,
        hkv: usize,
        d: usize,
        scale: f32,
        softcap: f32,
    ) -> Result<(Self, Self)> {
        if d > 128 || k.dtype != self.dtype || v.dtype != self.dtype {
            bail!("flash_attn_flashmask_fwd: expected matching F32/F16/BF16 with d <= 128");
        }
        let sfx = half_sfx(self.dtype, "flash-attn-fm")?;
        let rows = b * lq * hq;
        let out = self.device.alloc((rows * d).max(1) * self.esz())?;
        let lse = self.device.alloc(rows.max(1) * 4)?;
        if rows > 0 && lk > 0 && d > 0 {
            let func = self
                .device
                .get_func(Module::FlashAttn, &format!("fa_fm_d128_{sfx}"))?;
            let (br, bc) = (16usize, 32usize);
            let smem = att::tile_smem_bytes(d, br, bc);
            let mut a = LaunchArgs::new();
            a.ptr(self.ptr_at(0))
                .ptr(k.ptr_at(0))
                .ptr(v.ptr_at(0))
                .ptr(out.as_ptr())
                .ptr(lse.as_ptr())
                .ptr(lts.map(|s| s.ptr_at(0)).unwrap_or(null()))
                .ptr(lte.map(|s| s.ptr_at(0)).unwrap_or(null()))
                .ptr(uts.map(|s| s.ptr_at(0)).unwrap_or(null()))
                .ptr(ute.map(|s| s.ptr_at(0)).unwrap_or(null()))
                .ptr(tile_bounds.map(|s| s.ptr_at(0)).unwrap_or(null()))
                .ptr(kv_log_mass.map(|s| s.ptr_at(0)).unwrap_or(null()))
                .u32(lq as u32)
                .u32(lk as u32)
                .u32(hq as u32)
                .u32(hkv as u32)
                .u32(d as u32)
                .usize(lq * hq * d)
                .usize(hq * d)
                .usize(d)
                .usize(lk * hkv * d)
                .usize(hkv * d)
                .usize(d)
                .usize(lk * hkv * d)
                .usize(hkv * d)
                .usize(d)
                .f32(scale)
                .f32(softcap);
            let grid = (lq.div_ceil(br).max(1) as u32, hq as u32, b as u32);
            self.device
                .launch(func, grid, (FA_THREADS as u32, 1, 1), smem as u32, &mut a)?;
        }
        Ok((
            Self::new(out, self.dtype, self.device.clone()),
            Self::new(lse, DType::F32, self.device.clone()),
        ))
    }

    /// K6: LSE-Reusing KV-Column-Parallel FlashAttention Backward on ROCm.
    /// Contiguous `[B, L, H, D]` layout (`D <= 128`); `tile_bounds` (if supplied) must use `BC = 16`.
    /// Returns `(dq_f32, dk, dv)`.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_flashmask_bwd(
        &self,
        k: &Self,
        v: &Self,
        o: &Self,
        d_out: &Self,
        lse: &Self,
        lts: Option<&Self>,
        lte: Option<&Self>,
        uts: Option<&Self>,
        ute: Option<&Self>,
        tile_bounds_bc16: Option<&Self>,
        kv_log_mass: Option<&Self>,
        b: usize,
        lq: usize,
        lk: usize,
        hq: usize,
        hkv: usize,
        d: usize,
        scale: f32,
    ) -> Result<(Self, Self, Self)> {
        if d > 128 || k.dtype != self.dtype || v.dtype != self.dtype || o.dtype != self.dtype || d_out.dtype != self.dtype {
            bail!("flash_attn_flashmask_bwd: expected matching F32/F16/BF16 with d <= 128");
        }
        let sfx = half_sfx(self.dtype, "flash-attn-bwd")?;
        let total_q_rows = b * lq * hq;
        let total_k_rows = b * lk * hkv;
        let dq_buf = self.device.alloc_zeros((total_q_rows * d).max(1) * 4)?;
        let dk_buf = self.device.alloc_zeros((total_k_rows * d).max(1) * self.esz())?;
        let dv_buf = self.device.alloc_zeros((total_k_rows * d).max(1) * self.esz())?;
        if total_q_rows > 0 && lk > 0 && d > 0 {
            let delta_buf = self.device.alloc(total_q_rows * 4)?;
            let prep = self
                .device
                .get_func(Module::FlashAttn, &format!("fa_bwd_prep_{sfx}"))?;
            let mut ap = LaunchArgs::new();
            ap.ptr(o.ptr_at(0))
                .ptr(d_out.ptr_at(0))
                .ptr(delta_buf.as_ptr())
                .u32(total_q_rows as u32)
                .u32(d as u32);
            self.device.launch(
                prep,
                (total_q_rows as u32, 1, 1),
                (FA_THREADS as u32, 1, 1),
                (FA_THREADS * 4) as u32,
                &mut ap,
            )?;

            let bwd = self
                .device
                .get_func(Module::FlashAttn, &format!("fa_bwd_d128_{sfx}"))?;
            let (br, bc) = (16usize, 16usize);
            let smem = (2 * (br + bc) * (d + 1) + 2 * br * bc) * 4;
            let mut ab = LaunchArgs::new();
            ab.ptr(self.ptr_at(0))
                .ptr(k.ptr_at(0))
                .ptr(v.ptr_at(0))
                .ptr(d_out.ptr_at(0))
                .ptr(lse.ptr_at(0))
                .ptr(delta_buf.as_ptr())
                .ptr(dq_buf.as_ptr())
                .ptr(dk_buf.as_ptr())
                .ptr(dv_buf.as_ptr())
                .ptr(lts.map(|s| s.ptr_at(0)).unwrap_or(null()))
                .ptr(lte.map(|s| s.ptr_at(0)).unwrap_or(null()))
                .ptr(uts.map(|s| s.ptr_at(0)).unwrap_or(null()))
                .ptr(ute.map(|s| s.ptr_at(0)).unwrap_or(null()))
                .ptr(tile_bounds_bc16.map(|s| s.ptr_at(0)).unwrap_or(null()))
                .ptr(kv_log_mass.map(|s| s.ptr_at(0)).unwrap_or(null()))
                .u32(lq as u32)
                .u32(lk as u32)
                .u32(hq as u32)
                .u32(hkv as u32)
                .u32(d as u32)
                .usize(lq * hq * d)
                .usize(hq * d)
                .usize(d)
                .usize(lk * hkv * d)
                .usize(hkv * d)
                .usize(d)
                .usize(lk * hkv * d)
                .usize(hkv * d)
                .usize(d)
                .f32(scale);
            let grid = (lk.div_ceil(bc).max(1) as u32, hkv as u32, b as u32);
            self.device
                .launch(bwd, grid, (FA_THREADS as u32, 1, 1), smem as u32, &mut ab)?;
        }
        Ok((
            Self::new(dq_buf, DType::F32, self.device.clone()),
            Self::new(dk_buf, self.dtype, self.device.clone()),
            Self::new(dv_buf, self.dtype, self.device.clone()),
        ))
    }
}
