//! Tests for Stanza synthetic distillation PR 0 ~ PR 3 kernels (`nlp_nms_ops` & `bank_top2_cs`):
//! 1. Host-emulated C++20 kernel tests (`CANDLE_ACCEL_HOST=1`) covering PR 2 padding isolation,
//!    PR 3 Q8_0 CSR segment pooling & Direction A prefix-skip pooling, and PR 1 BankTop2Stats (`V=65`).
//! 2. `PackedSyntaxHead` & `StaticNmsEncoder` safe Q8_0 mmap loading and length/alignment error guards.
//! 3. CPU / Vulkan parity across GPU dispatch (`B=4`), `QVulkanStorage::gpu == None` fallback (`V=4, D=64`),
//!    micro-batch bypass (`B=2`), and `D > 1024` explicit rejection.

use candle::accel::lm_head::{
    cpu_fused_bank_top2_cs_f32, cpu_logits_bank_top2_cs_f32, unpack_bank_top2_u32,
};
use candle::accel::nlp_nms::{
    bidir_dwconv1d_norm_cpu, hidden_segpool_gate_cpu, q8_sif_segpool_cpu,
};
use candle::lm_head::{fused_bank_top2_cs, logits_bank_top2_cs, CsGuardParams};
use candle::nlp_nms::{bidir_dwconv1d_norm, hidden_segpool_gate, q8_sif_segpool};
use candle::quantized::{GgmlDType, QStorage, QTensor};
use candle::{DType, Device, Tensor};
use candle_nn::nlp_nms::{
    PackedSyntaxHead, StaticNmsEncoder, PACKED_OUT_DIM, Q8_BLOCK_BYTES, QK8_0,
};
use half::f16;
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::PathBuf;

fn det(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    if s == 0 {
        s = 1;
    }
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn encode_q8_bytes(w: &[f32], cols: usize) -> Vec<u8> {
    assert!(cols % QK8_0 == 0);
    let nb = w.len() / QK8_0;
    let mut out = Vec::with_capacity(nb * Q8_BLOCK_BYTES);
    for b in 0..nb {
        let blk = &w[b * QK8_0..(b + 1) * QK8_0];
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d_f16 = f16::from_f32(amax / 127.0);
        let d_f32 = d_f16.to_f32();
        let inv_d = if d_f32 > 0.0 { 1.0 / d_f32 } else { 0.0 };
        out.extend_from_slice(&d_f16.to_le_bytes());
        for &v in blk {
            let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

fn make_q8_qtensor(w: &[f32], rows: usize, cols: usize, dev: &Device) -> QTensor {
    let bytes = encode_q8_bytes(w, cols);
    let n_u16 = bytes.len().div_ceil(2);
    let mut aligned = vec![0u16; n_u16];
    unsafe {
        std::slice::from_raw_parts_mut(aligned.as_mut_ptr() as *mut u8, bytes.len())
            .copy_from_slice(&bytes);
        let qs = QStorage::from_data(
            Cow::Borrowed(std::slice::from_raw_parts(
                aligned.as_ptr() as *const u8,
                bytes.len(),
            )),
            dev,
            GgmlDType::Q8_0,
        )
        .unwrap();
        QTensor::new(qs, (rows, cols)).unwrap()
    }
}

fn gpu_device() -> Option<Device> {
    #[cfg(feature = "cuda")]
    if let Ok(d) = Device::new_cuda(0) {
        return Some(d);
    }
    #[cfg(feature = "rocm")]
    if let Ok(d) = Device::new_rocm(0) {
        return Some(d);
    }
    #[cfg(feature = "vulkan")]
    if let Ok(d) = Device::new_vulkan(0) {
        return Some(d);
    }
    None
}

// ---------------------------------------------------------------------------
// Host-emulated C++20 kernel harness
// ---------------------------------------------------------------------------

fn find_cxx() -> Option<String> {
    if let Ok(v) = std::env::var("CXX") {
        if !v.trim().is_empty() {
            return Some(v);
        }
    }
    let mut candidates = Vec::new();
    if cfg!(windows) {
        if let Ok(entries) = std::fs::read_dir(r"C:\Program Files\AMD\ROCm") {
            let mut dirs: Vec<_> = entries.filter_map(|e| e.ok()).map(|e| e.path()).collect();
            dirs.sort();
            for d in dirs.into_iter().rev() {
                let p = d.join("bin").join("clang++.exe");
                if p.is_file() {
                    candidates.push(p.to_string_lossy().into_owned());
                }
            }
        }
        candidates.extend(
            [
                r"C:\Program Files\LLVM\bin\clang++.exe",
                "clang++",
                "g++",
                "cl",
            ]
            .into_iter()
            .map(String::from),
        );
    } else {
        candidates.extend(["c++", "clang++", "g++"].into_iter().map(String::from));
    }
    for cand in candidates {
        if std::path::Path::new(&cand).is_file() {
            return Some(cand);
        }
        if std::process::Command::new(&cand).arg("--version").output().is_ok() {
            return Some(cand);
        }
    }
    None
}

fn host_harness() -> Option<&'static std::path::Path> {
    use std::process::Command;
    static BIN: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    BIN.get_or_init(|| {
        let cxx = find_cxx()?;
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        let src = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("candle-core")
            .join("kernels")
            .join("tests")
            .join("nlp_nms_host_test.cpp");
        let stem = std::path::Path::new(&cxx)
            .file_stem()
            .map(|s| s.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        let msvc = stem == "cl" || stem == "clang-cl";
        let bin = dir.join(if cfg!(windows) {
            "nlp_nms_host_test.exe"
        } else {
            "nlp_nms_host_test"
        });
        let mut cmd = Command::new(&cxx);
        if msvc {
            cmd.args(["/nologo", "/std:c++20", "/O2", "/EHsc"])
                .arg(format!("/Fe:{}", bin.display()))
                .arg(format!("/Fo:{}\\", dir.display()))
                .arg(&src);
        } else {
            cmd.args(["-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-o"])
                .arg(&bin)
                .arg(&src);
        }
        match cmd.output() {
            Ok(o) if o.status.success() => Some(bin),
            Ok(o) => {
                eprintln!(
                    "skipping nlp_nms host tests: {cxx} failed\n{}{}",
                    String::from_utf8_lossy(&o.stdout),
                    String::from_utf8_lossy(&o.stderr)
                );
                None
            }
            Err(e) => {
                eprintln!("skipping nlp_nms host tests ({cxx}: {e})");
                None
            }
        }
    })
    .as_deref()
}

#[derive(Default)]
struct HostArrays(std::collections::BTreeMap<String, (u8, Vec<u8>)>);

impl HostArrays {
    fn f32(&mut self, name: &str, v: &[f32]) -> &mut Self {
        self.0
            .insert(name.into(), (0, v.iter().flat_map(|x| x.to_le_bytes()).collect()));
        self
    }
    fn u32(&mut self, name: &str, v: &[u32]) -> &mut Self {
        self.0
            .insert(name.into(), (1, v.iter().flat_map(|x| x.to_le_bytes()).collect()));
        self
    }
    fn bytes(&mut self, name: &str, v: &[u8]) -> &mut Self {
        self.0.insert(name.into(), (4, v.to_vec()));
        self
    }
    fn str(&mut self, name: &str, s: &str) -> &mut Self {
        self.0.insert(name.into(), (4, s.as_bytes().to_vec()));
        self
    }
    fn get_u32(&self, name: &str) -> Vec<u32> {
        self.0[name]
            .1
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
    fn get_f32(&self, name: &str) -> Vec<f32> {
        self.0[name]
            .1
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
}

fn host_run(bin: &std::path::Path, input: &HostArrays) -> HostArrays {
    use std::io::{Read, Write};
    static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let pid = std::process::id();
    let inp = dir.join(format!("snms_in_{pid}_{n}.bin"));
    let outp = dir.join(format!("snms_out_{pid}_{n}.bin"));
    {
        let mut f = std::fs::File::create(&inp).unwrap();
        for (name, (kind, bytes)) in &input.0 {
            f.write_all(&(name.len() as u32).to_le_bytes()).unwrap();
            f.write_all(name.as_bytes()).unwrap();
            f.write_all(&[*kind]).unwrap();
            f.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
            f.write_all(bytes).unwrap();
        }
    }
    let st = std::process::Command::new(bin).arg(&inp).arg(&outp).status().unwrap();
    assert!(st.success(), "nlp_nms_host_test failed: {st}");
    let mut buf = Vec::new();
    std::fs::File::open(&outp).unwrap().read_to_end(&mut buf).unwrap();
    let _ = std::fs::remove_file(&inp);
    let _ = std::fs::remove_file(&outp);

    let mut out = HostArrays::default();
    let mut pos = 0usize;
    while pos < buf.len() {
        let nl = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        let name = String::from_utf8(buf[pos..pos + nl].to_vec()).unwrap();
        pos += nl;
        let kind = buf[pos];
        pos += 1;
        let nb = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        let bytes = buf[pos..pos + nb].to_vec();
        pos += nb;
        out.0.insert(name, (kind, bytes));
    }
    out
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .fold(0.0f32, |m, (&x, &y)| {
            assert!(x.is_finite() && y.is_finite(), "non-finite detected: {x} vs {y}");
            m.max((x - y).abs())
        })
}

#[test]
fn host_emulated_nlp_nms_and_bank_top2_kernels() {
    let Some(bin) = host_harness() else {
        eprintln!("no C++20 compiler available; skipping nlp_nms host emulation");
        return;
    };

    // 1) PR 2: padding isolation (1e4 poison in w >= word_lens[1] = 3)
    let (b, w, d) = (2usize, 8usize, 288usize);
    let mut x = det(b * w * d, 101);
    for wi in 3..w {
        for c in 0..d {
            x[(1 * w + wi) * d + c] = 10_000.0;
        }
    }
    let word_lens = [8u32, 3u32];
    let dw = det(3 * 3 * d, 102);
    let db = det(d, 103);
    let lg = det(d, 104);
    let rw = det(d, 105);
    let eps = 1e-6f32;
    let y_ref = bidir_dwconv1d_norm_cpu(
        &x,
        Some(&word_lens),
        &dw,
        Some(&db),
        Some(&lg),
        Some(&rw),
        b,
        w,
        d,
        eps,
    );
    let mut req = HostArrays::default();
    req.str("op", "dwconv")
        .u32("dtype", &[0])
        .u32("dims", &[b as u32, w as u32, d as u32])
        .f32("eps", &[eps])
        .f32("x", &x)
        .u32("word_lens", &word_lens)
        .f32("dw_weight", &dw)
        .f32("dw_bias", &db)
        .f32("local_gate", &lg)
        .f32("rms_weight", &rw);
    let res = host_run(bin, &req);
    let y_host = res.get_f32("y");
    assert!(max_diff(&y_host, &y_ref) <= 1e-5);
    // Padded region must be strictly 0.0
    for wi in 3..w {
        for c in 0..d {
            assert_eq!(y_host[(1 * w + wi) * d + c], 0.0);
        }
    }

    // 2) PR 3a: Q8_0 CSR segpool + conditional OOV gate
    let v = 32usize;
    let vocab_f = det(v * d, 201);
    let vocab_q8 = encode_q8_bytes(&vocab_f, d);
    let sub_ids = [1u32, 3, 7, 12, 20, 2, 5];
    let word_ptr = [0u32, 2, 3, 3, 5, 7, 7]; // B=2, W=3 -> 6 words (2 empty)
    let sif = det(v, 202).into_iter().map(|x| x.abs() + 0.1).collect::<Vec<_>>();
    let sg = det(d, 203);
    let wf = [0.2f32, 0.1, 0.8, 0.6, 0.0, 0.0, 0.5, 0.0, 0.1, 0.9, 0.0, 0.0];
    let ov = det(2 * 3 * d, 204);
    let ocs = det(d, 205);
    let beta = [2.0f32, 1.5, -0.2, -0.5];
    let q_ref = q8_sif_segpool_cpu(
        &vocab_q8,
        &sub_ids,
        &word_ptr,
        Some(&sif),
        Some(&sg),
        Some(&wf),
        Some(&ov),
        Some(&ocs),
        beta,
        2,
        3,
        d,
        v,
    );
    let mut req = HostArrays::default();
    req.str("op", "q8_segpool")
        .u32("dims", &[2, 3, d as u32, v as u32, 1])
        .f32("gate_beta", &beta)
        .bytes("vocab_q8", &vocab_q8)
        .u32("sub_ids", &sub_ids)
        .u32("word_ptr", &word_ptr)
        .f32("sif_weights", &sif)
        .f32("subword_gate", &sg)
        .f32("word_feats", &wf)
        .f32("oov_vec", &ov)
        .f32("oov_char_scale", &ocs);
    let q_host = host_run(bin, &req).get_f32("y");
    assert!(max_diff(&q_host, &q_ref) <= 1e-5);

    // 3) PR 3b: Hidden segment pool with prefix_len=4
    let (hb, hw, hs, prefix_len) = (2usize, 3usize, 10usize, 4usize);
    let hidden = det(hb * hs * d, 301);
    let h_ref = hidden_segpool_gate_cpu(&hidden, &word_ptr, Some(&sg), hb, hw, hs, d, prefix_len);
    let mut req = HostArrays::default();
    req.str("op", "hidden_segpool")
        .u32("dims", &[hb as u32, hw as u32, hs as u32, d as u32, prefix_len as u32])
        .f32("hidden", &hidden)
        .u32("word_ptr", &word_ptr)
        .f32("subword_gate", &sg);
    let h_host = host_run(bin, &req).get_f32("y");
    assert!(max_diff(&h_host, &h_ref) <= 1e-5);

    // 4) PR 1: BankTop2Stats (V=65 tile boundary tie at 31 vs 32, guard_top2=true)
    let (m, vb, k) = (5usize, 65usize, 64usize);
    let x_b = det(m * k, 401);
    let mut w_b = det(vb * k, 402);
    // Force exact tile-boundary tie between row 31 and row 32 in W
    for kk in 0..k {
        w_b[32 * k + kk] = w_b[31 * k + kk];
    }
    let mut bias_b = det(vb, 403);
    bias_b[32] = bias_b[31];
    let cids: Vec<u32> = (0..vb as u32).map(|i| 1000 + i).collect();
    let mu_r = det(k, 404);
    let (wb, bm) = (0.35f32, 0.1f32);

    let ref_rows = cpu_fused_bank_top2_cs_f32(
        &x_b,
        &w_b,
        Some(&bias_b),
        Some(&cids),
        Some(&mu_r),
        wb,
        bm,
        true,
        true,
        m,
        vb,
        k,
    );
    let mut req = HostArrays::default();
    req.str("op", "bank_top2_dense")
        .u32("dims", &[m as u32, vb as u32, k as u32, 1, 1])
        .f32("fparams", &[wb, bm])
        .f32("x", &x_b)
        .f32("w", &w_b)
        .f32("bias", &bias_b)
        .u32("core_ids", &cids)
        .f32("mu_rest", &mu_r);
    let host_rows = unpack_bank_top2_u32(&host_run(bin, &req).get_u32("packed")).unwrap();
    for (r, h) in ref_rows.iter().zip(host_rows.iter()) {
        assert_eq!(r.top1_id, h.top1_id);
        assert_eq!(r.top2_id, h.top2_id);
        assert_eq!(r.rescue_cold, h.rescue_cold);
        assert!((r.top1_val - h.top1_val).abs() <= 1e-4);
        assert!((r.top2_val - h.top2_val).abs() <= 1e-4);
        assert!((r.mean - h.mean).abs() <= 1e-4);
        assert!((r.sd - h.sd).abs() <= 1e-4);
    }

    let sub_logits = det(m * vb, 405);
    let ref_l = cpu_logits_bank_top2_cs_f32(
        &sub_logits,
        vb,
        Some(&cids),
        Some(&x_b),
        Some(&mu_r),
        wb,
        bm,
        true,
        true,
        m,
        vb,
        k,
    );
    let mut req = HostArrays::default();
    req.str("op", "bank_top2_logits")
        .u32("dims", &[m as u32, vb as u32, k as u32, 1, 1, vb as u32])
        .f32("fparams", &[wb, bm])
        .f32("sub_logits", &sub_logits)
        .f32("hidden", &x_b)
        .u32("core_ids", &cids)
        .f32("mu_rest", &mu_r);
    let host_l = unpack_bank_top2_u32(&host_run(bin, &req).get_u32("packed")).unwrap();
    for (r, h) in ref_l.iter().zip(host_l.iter()) {
        assert_eq!(r.top1_id, h.top1_id);
        assert_eq!(r.top2_id, h.top2_id);
        assert_eq!(r.rescue_cold, h.rescue_cold);
        assert!((r.top1_val - h.top1_val).abs() <= 1e-4);
        assert!((r.mean - h.mean).abs() <= 1e-4);
        assert!((r.sd - h.sd).abs() <= 1e-4);
    }
}

#[test]
fn packed_syntax_head_and_static_encoder_safetensors() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let path = dir.join(format!("test_stanza_static_{}.safetensors", std::process::id()));
    let (v, d) = (32usize, 288usize);

    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    let vq_bytes = encode_q8_bytes(&det(v * d, 1), d);
    let wp_bytes = encode_q8_bytes(&det(PACKED_OUT_DIM * d, 2), d);

    tensors.insert(
        "vocab.table.q8_0".into(),
        Tensor::from_vec(vq_bytes, (v, (d / QK8_0) * Q8_BLOCK_BYTES), &Device::Cpu).unwrap(),
    );
    tensors.insert(
        "vocab.sif_weights".into(),
        Tensor::from_vec(vec![0.8f32; v], (v,), &Device::Cpu).unwrap(),
    );
    tensors.insert(
        "oov.char_scale".into(),
        Tensor::from_vec(det(d, 3), (d,), &Device::Cpu).unwrap(),
    );
    tensors.insert(
        "oov.gate_beta".into(),
        Tensor::from_vec(vec![1.0f32, 1.0, -0.1, -0.5], (4,), &Device::Cpu).unwrap(),
    );
    tensors.insert(
        "stem.subword_gate.weight".into(),
        Tensor::from_vec(det(d, 4), (d,), &Device::Cpu).unwrap(),
    );
    tensors.insert(
        "conv.dw_taps.weight".into(),
        Tensor::from_vec(det(3 * 3 * d, 5), (3, 3, d), &Device::Cpu).unwrap(),
    );
    tensors.insert(
        "conv.dw_taps.bias".into(),
        Tensor::from_vec(det(d, 6), (d,), &Device::Cpu).unwrap(),
    );
    tensors.insert(
        "conv.local_gate".into(),
        Tensor::from_vec(det(d, 7), (d,), &Device::Cpu).unwrap(),
    );
    tensors.insert(
        "conv.rms_norm.weight".into(),
        Tensor::from_vec(vec![1.0f32; d], (d,), &Device::Cpu).unwrap(),
    );
    tensors.insert(
        "head.w_packed.q8_0".into(),
        Tensor::from_vec(wp_bytes, (PACKED_OUT_DIM, (d / QK8_0) * Q8_BLOCK_BYTES), &Device::Cpu)
            .unwrap(),
    );
    tensors.insert(
        "head.b_packed".into(),
        Tensor::from_vec(det(PACKED_OUT_DIM, 8), (PACKED_OUT_DIM,), &Device::Cpu).unwrap(),
    );
    tensors.insert(
        "head.root_arc_k".into(),
        Tensor::from_vec(det(64, 9), (64,), &Device::Cpu).unwrap(),
    );
    tensors.insert(
        "head.root_rel_k".into(),
        Tensor::from_vec(det(64, 10), (64,), &Device::Cpu).unwrap(),
    );
    tensors.insert(
        "head.arc_rel_bias".into(),
        Tensor::from_vec(det(33, 11), (33,), &Device::Cpu).unwrap(),
    );
    tensors.insert(
        "head.deprel_biaffine".into(),
        Tensor::from_vec(det(8 * 64 * 64, 12), (8, 64, 64), &Device::Cpu).unwrap(),
    );
    tensors.insert(
        "calib.scalars".into(),
        Tensor::from_vec(vec![10.0f32, -5.0, 0.35, 1e-3, 100.0, 0.999], (6,), &Device::Cpu)
            .unwrap(),
    );
    candle::safetensors::save(&tensors, &path).unwrap();

    let (b, w) = (4usize, 5usize);
    let sub_ids_v: Vec<u32> = (0..(b * w * 2) as u32).map(|i| i % (v as u32)).collect();
    let word_ptr_v: Vec<u32> = (0..=(b * w) as u32).map(|i| i * 2).collect();

    let cpu_enc = unsafe { StaticNmsEncoder::load_mmap(&path, &Device::Cpu) }.unwrap();
    let cpu_out = cpu_enc
        .forward_batch(
            &Tensor::from_vec(sub_ids_v.clone(), (sub_ids_v.len(),), &Device::Cpu).unwrap(),
            &Tensor::from_vec(word_ptr_v.clone(), (word_ptr_v.len(),), &Device::Cpu).unwrap(),
            None,
            None,
            None,
            b,
            w,
        )
        .unwrap();
    let arcs_cpu = cpu_enc.head.score_arcs(&cpu_out.q_arc, &cpu_out.k_arc).unwrap();
    assert_eq!(arcs_cpu.dims(), &[b, w, w + 1]);
    let heads = vec![vec![0, 1, 2, 2, 1]; b];
    let rels_cpu = cpu_enc
        .head
        .score_deprel_for_heads(&cpu_out.q_rel, &cpu_out.k_rel, &heads)
        .unwrap();
    assert_eq!(rels_cpu.len(), b);
    assert_eq!(rels_cpu[0].len(), w);

    if let Some(dev) = gpu_device() {
        let gpu_enc = unsafe { StaticNmsEncoder::load_mmap(&path, &dev) }.unwrap();
        let gpu_out = gpu_enc
            .forward_batch(
                &Tensor::from_vec(sub_ids_v, (b * w * 2,), &dev).unwrap(),
                &Tensor::from_vec(word_ptr_v, (b * w + 1,), &dev).unwrap(),
                None,
                None,
                None,
                b,
                w,
            )
            .unwrap();
        let p_c = cpu_out.p_head.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let p_g = gpu_out
            .p_head
            .to_device(&Device::Cpu)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(max_diff(&p_c, &p_g) <= 5e-3);
    }

    // Corrupt Q8_0 byte length must return Err, never panic in as_t_slice!
    let bad_path = dir.join(format!("test_stanza_bad_{}.safetensors", std::process::id()));
    tensors.insert(
        "head.w_packed.q8_0".into(),
        Tensor::from_vec(vec![0u8; 17], (17,), &Device::Cpu).unwrap(),
    );
    candle::safetensors::save(&tensors, &bad_path).unwrap();
    let bad_res = unsafe { PackedSyntaxHead::load_mmap(&bad_path, d, &Device::Cpu) };
    assert!(bad_res.is_err());

    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(&bad_path);
}

#[test]
fn nlp_nms_gpu_and_bypass_parity() {
    // 1) Explicit error when D > 1024
    let bad_x = Tensor::zeros((1, 4, 1056), DType::F32, &Device::Cpu).unwrap();
    let bad_w = Tensor::zeros((3, 3, 1056), DType::F32, &Device::Cpu).unwrap();
    assert!(bidir_dwconv1d_norm(&bad_x, None, &bad_w, None, None, None, 1e-6).is_err());

    let Some(dev) = gpu_device() else {
        return;
    };

    // 2) GPU execution (b = 4 >= min_gpu_batch): PR 2 + PR 3a (GpuQuant true & false) + PR 3b + PR 1
    let (b, w, d) = (4usize, 6usize, 288usize);
    let mut x_v = det(b * w * d, 501);
    for c in 0..d {
        x_v[(1 * w + 4) * d + c] = 10_000.0;
        x_v[(1 * w + 5) * d + c] = 10_000.0;
    }
    let wl_v = [6u32, 4, 5, 3];
    let dw_v = det(3 * 3 * d, 502);
    let db_v = det(d, 503);
    let lg_v = det(d, 504);
    let rw_v = det(d, 505);

    let y_cpu = bidir_dwconv1d_norm(
        &Tensor::from_vec(x_v.clone(), (b, w, d), &Device::Cpu).unwrap(),
        Some(&Tensor::from_vec(wl_v.to_vec(), (b,), &Device::Cpu).unwrap()),
        &Tensor::from_vec(dw_v.clone(), (3, 3, d), &Device::Cpu).unwrap(),
        Some(&Tensor::from_vec(db_v.clone(), (d,), &Device::Cpu).unwrap()),
        Some(&Tensor::from_vec(lg_v.clone(), (d,), &Device::Cpu).unwrap()),
        Some(&Tensor::from_vec(rw_v.clone(), (d,), &Device::Cpu).unwrap()),
        1e-6,
    )
    .unwrap()
    .flatten_all()
    .unwrap()
    .to_vec1::<f32>()
    .unwrap();
    let y_gpu = bidir_dwconv1d_norm(
        &Tensor::from_vec(x_v.clone(), (b, w, d), &dev).unwrap(),
        Some(&Tensor::from_vec(wl_v.to_vec(), (b,), &dev).unwrap()),
        &Tensor::from_vec(dw_v.clone(), (3, 3, d), &dev).unwrap(),
        Some(&Tensor::from_vec(db_v.clone(), (d,), &dev).unwrap()),
        Some(&Tensor::from_vec(lg_v.clone(), (d,), &dev).unwrap()),
        Some(&Tensor::from_vec(rw_v.clone(), (d,), &dev).unwrap()),
        1e-6,
    )
    .unwrap()
    .to_device(&Device::Cpu)
    .unwrap()
    .flatten_all()
    .unwrap()
    .to_vec1::<f32>()
    .unwrap();
    assert!(max_diff(&y_cpu, &y_gpu) <= 1e-4);

    // 3) Micro-batch bypass (b = 2 < min_gpu_batch) must still match CPU oracle cleanly
    let (b2, w2) = (2usize, 4usize);
    let x2 = det(b2 * w2 * d, 506);
    let y2_cpu = bidir_dwconv1d_norm(
        &Tensor::from_vec(x2.clone(), (b2, w2, d), &Device::Cpu).unwrap(),
        None,
        &Tensor::from_vec(dw_v.clone(), (3, 3, d), &Device::Cpu).unwrap(),
        Some(&Tensor::from_vec(db_v.clone(), (d,), &Device::Cpu).unwrap()),
        None,
        None,
        1e-6,
    )
    .unwrap()
    .flatten_all()
    .unwrap()
    .to_vec1::<f32>()
    .unwrap();
    let y2_gpu = bidir_dwconv1d_norm(
        &Tensor::from_vec(x2, (b2, w2, d), &dev).unwrap(),
        None,
        &Tensor::from_vec(dw_v, (3, 3, d), &dev).unwrap(),
        Some(&Tensor::from_vec(db_v, (d,), &dev).unwrap()),
        None,
        None,
        1e-6,
    )
    .unwrap()
    .to_device(&Device::Cpu)
    .unwrap()
    .flatten_all()
    .unwrap()
    .to_vec1::<f32>()
    .unwrap();
    assert!(max_diff(&y2_cpu, &y2_gpu) <= 1e-5);

    // 4a) q8_sif_segpool with V=32, D=288 (288 blocks >= 64 -> GpuQuant resident)
    let v_big = 32usize;
    let q_big_cpu = make_q8_qtensor(&det(v_big * d, 601), v_big, d, &Device::Cpu);
    let q_big_gpu = make_q8_qtensor(&det(v_big * d, 601), v_big, d, &dev);
    let mut sid_big = Vec::new();
    let mut wp_big = Vec::with_capacity(b * w + 1);
    for i in 0..(b * w) {
        wp_big.push(sid_big.len() as u32);
        if i % 5 != 4 {
            sid_big.push((i % v_big) as u32);
            sid_big.push(((i * 3 + 1) % v_big) as u32);
        }
    }
    wp_big.push(sid_big.len() as u32);
    let sif_big = vec![0.75f32; v_big];
    let sg_big = det(d, 602);
    let wf_big = det(b * w * 2, 603);
    let ov_big = det(b * w * d, 604);
    let ocs_big = det(d, 605);
    let beta = [1.5f32, 0.8, -0.1, -0.3];

    let s_cpu = q8_sif_segpool(
        &q_big_cpu,
        &Tensor::from_vec(sid_big.clone(), (sid_big.len(),), &Device::Cpu).unwrap(),
        &Tensor::from_vec(wp_big.clone(), (wp_big.len(),), &Device::Cpu).unwrap(),
        Some(&Tensor::from_vec(sif_big.clone(), (v_big,), &Device::Cpu).unwrap()),
        Some(&Tensor::from_vec(sg_big.clone(), (d,), &Device::Cpu).unwrap()),
        Some(&Tensor::from_vec(wf_big.clone(), (b, w, 2), &Device::Cpu).unwrap()),
        Some(&Tensor::from_vec(ov_big.clone(), (b, w, d), &Device::Cpu).unwrap()),
        Some(&Tensor::from_vec(ocs_big.clone(), (d,), &Device::Cpu).unwrap()),
        beta,
        b,
        w,
    )
    .unwrap()
    .flatten_all()
    .unwrap()
    .to_vec1::<f32>()
    .unwrap();
    let s_gpu = q8_sif_segpool(
        &q_big_gpu,
        &Tensor::from_vec(sid_big.clone(), (sid_big.len(),), &dev).unwrap(),
        &Tensor::from_vec(wp_big.clone(), (wp_big.len(),), &dev).unwrap(),
        Some(&Tensor::from_vec(sif_big, (v_big,), &dev).unwrap()),
        Some(&Tensor::from_vec(sg_big.clone(), (d,), &dev).unwrap()),
        Some(&Tensor::from_vec(wf_big, (b, w, 2), &dev).unwrap()),
        Some(&Tensor::from_vec(ov_big, (b, w, d), &dev).unwrap()),
        Some(&Tensor::from_vec(ocs_big, (d,), &dev).unwrap()),
        beta,
        b,
        w,
    )
    .unwrap()
    .to_device(&Device::Cpu)
    .unwrap()
    .flatten_all()
    .unwrap()
    .to_vec1::<f32>()
    .unwrap();
    assert!(max_diff(&s_cpu, &s_gpu) <= 1e-4);

    // 4b) q8_sif_segpool with V=4, D=64 (8 blocks < 64 -> GpuQuant is None on Vulkan, must safely fallback!)
    let (v_sm, d_sm) = (4usize, 64usize);
    let q_sm_cpu = make_q8_qtensor(&det(v_sm * d_sm, 611), v_sm, d_sm, &Device::Cpu);
    let q_sm_gpu = make_q8_qtensor(&det(v_sm * d_sm, 611), v_sm, d_sm, &dev);
    let sid_sm: Vec<u32> = sid_big.iter().map(|&x| x % (v_sm as u32)).collect();
    let sm_cpu = q8_sif_segpool(
        &q_sm_cpu,
        &Tensor::from_vec(sid_sm.clone(), (sid_sm.len(),), &Device::Cpu).unwrap(),
        &Tensor::from_vec(wp_big.clone(), (wp_big.len(),), &Device::Cpu).unwrap(),
        None,
        None,
        None,
        None,
        None,
        [0.0; 4],
        b,
        w,
    )
    .unwrap()
    .flatten_all()
    .unwrap()
    .to_vec1::<f32>()
    .unwrap();
    let sm_gpu = q8_sif_segpool(
        &q_sm_gpu,
        &Tensor::from_vec(sid_sm, (sid_big.len(),), &dev).unwrap(),
        &Tensor::from_vec(wp_big.clone(), (wp_big.len(),), &dev).unwrap(),
        None,
        None,
        None,
        None,
        None,
        [0.0; 4],
        b,
        w,
    )
    .unwrap()
    .to_device(&Device::Cpu)
    .unwrap()
    .flatten_all()
    .unwrap()
    .to_vec1::<f32>()
    .unwrap();
    assert!(max_diff(&sm_cpu, &sm_gpu) <= 1e-4);

    // 5) PR 3b hidden_segpool_gate parity
    let s_len = 24usize;
    let h_v = det(b * s_len * d, 620);
    let h_cpu = hidden_segpool_gate(
        &Tensor::from_vec(h_v.clone(), (b, s_len, d), &Device::Cpu).unwrap(),
        &Tensor::from_vec(wp_big.clone(), (wp_big.len(),), &Device::Cpu).unwrap(),
        Some(&Tensor::from_vec(sg_big.clone(), (d,), &Device::Cpu).unwrap()),
        4,
        b,
        w,
    )
    .unwrap()
    .flatten_all()
    .unwrap()
    .to_vec1::<f32>()
    .unwrap();
    let h_gpu = hidden_segpool_gate(
        &Tensor::from_vec(h_v, (b, s_len, d), &dev).unwrap(),
        &Tensor::from_vec(wp_big, (b * w + 1,), &dev).unwrap(),
        Some(&Tensor::from_vec(sg_big, (d,), &dev).unwrap()),
        4,
        b,
        w,
    )
    .unwrap()
    .to_device(&Device::Cpu)
    .unwrap()
    .flatten_all()
    .unwrap()
    .to_vec1::<f32>()
    .unwrap();
    assert!(max_diff(&h_cpu, &h_gpu) <= 1e-4);

    // 6) PR 1 BankTop2 GPU vs CPU parity (V=65 tile boundary tie, guard_top2=true)
    let (m, vb, k) = (6usize, 65usize, 64usize);
    let xb = det(m * k, 701);
    let mut wb = det(vb * k, 702);
    for kk in 0..k {
        wb[32 * k + kk] = wb[31 * k + kk];
    }
    let mut bb = det(vb, 703);
    bb[32] = bb[31];
    let cids: Vec<u32> = (0..vb as u32).map(|i| 500 + i).collect();
    let mu_r = det(k, 704);
    let guard_cpu = CsGuardParams {
        mu_rest: Tensor::from_vec(mu_r.clone(), (k,), &Device::Cpu).unwrap(),
        w_rest_bound: 0.4,
        b_rest_max: 0.1,
    };
    let guard_gpu = CsGuardParams {
        mu_rest: Tensor::from_vec(mu_r, (k,), &dev).unwrap(),
        w_rest_bound: 0.4,
        b_rest_max: 0.1,
    };
    let b_cpu = fused_bank_top2_cs(
        &Tensor::from_vec(xb.clone(), (m, k), &Device::Cpu).unwrap(),
        &Tensor::from_vec(wb.clone(), (vb, k), &Device::Cpu).unwrap(),
        Some(&Tensor::from_vec(bb.clone(), (vb,), &Device::Cpu).unwrap()),
        Some(&Tensor::from_vec(cids.clone(), (vb,), &Device::Cpu).unwrap()),
        Some(&guard_cpu),
        true,
    )
    .unwrap()
    .download_rows()
    .unwrap();
    let b_gpu = fused_bank_top2_cs(
        &Tensor::from_vec(xb.clone(), (m, k), &dev).unwrap(),
        &Tensor::from_vec(wb, (vb, k), &dev).unwrap(),
        Some(&Tensor::from_vec(bb, (vb,), &dev).unwrap()),
        Some(&Tensor::from_vec(cids.clone(), (vb,), &dev).unwrap()),
        Some(&guard_gpu),
        true,
    )
    .unwrap()
    .download_rows()
    .unwrap();
    for (rc, rg) in b_cpu.iter().zip(b_gpu.iter()) {
        assert_eq!(rc.top1_id, rg.top1_id);
        assert_eq!(rc.top2_id, rg.top2_id);
        assert_eq!(rc.rescue_cold, rg.rescue_cold);
        assert!((rc.top1_val - rg.top1_val).abs() <= 1e-4);
        assert!((rc.top2_val - rg.top2_val).abs() <= 1e-4);
        assert!((rc.mean - rg.mean).abs() <= 1e-4);
        assert!((rc.sd - rg.sd).abs() <= 1e-4);
    }

    let sl = det(m * vb, 705);
    let bl_cpu = logits_bank_top2_cs(
        &Tensor::from_vec(sl.clone(), (m, vb), &Device::Cpu).unwrap(),
        Some(&Tensor::from_vec(xb.clone(), (m, k), &Device::Cpu).unwrap()),
        Some(&Tensor::from_vec(cids.clone(), (vb,), &Device::Cpu).unwrap()),
        Some(&guard_cpu),
        true,
    )
    .unwrap()
    .download_rows()
    .unwrap();
    let bl_gpu = logits_bank_top2_cs(
        &Tensor::from_vec(sl, (m, vb), &dev).unwrap(),
        Some(&Tensor::from_vec(xb, (m, k), &dev).unwrap()),
        Some(&Tensor::from_vec(cids, (vb,), &dev).unwrap()),
        Some(&guard_gpu),
        true,
    )
    .unwrap()
    .download_rows()
    .unwrap();
    for (rc, rg) in bl_cpu.iter().zip(bl_gpu.iter()) {
        assert_eq!(rc.top1_id, rg.top1_id);
        assert_eq!(rc.top2_id, rg.top2_id);
        assert_eq!(rc.rescue_cold, rg.rescue_cold);
        assert!((rc.top1_val - rg.top1_val).abs() <= 1e-4);
        assert!((rc.mean - rg.mean).abs() <= 1e-4);
        assert!((rc.sd - rg.sd).abs() <= 1e-4);
    }
}
