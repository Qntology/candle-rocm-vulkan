// Host-emulated C++20 tests for kernels/nlp_nms_ops_impl.h & PR 1 of kernels/lm_head_argmax_impl.h.
#define CANDLE_ACCEL_HOST 1
#include "../nlp_nms_ops_impl.h"
#include "../lm_head_argmax_impl.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

struct Arr {
    uint8_t kind = 0; // 0 f32, 1 u32, 2 u64, 3 i32, 4 bytes/str
    std::vector<uint8_t> bytes;
    template <typename T> const T *as() const { return reinterpret_cast<const T *>(bytes.data()); }
    template <typename T> size_t len() const { return bytes.size() / sizeof(T); }
};

using Arrays = std::map<std::string, Arr>;

static Arrays read_arrays(const char *path) {
    Arrays out;
    FILE *f = fopen(path, "rb");
    if (!f) throw std::runtime_error("cannot open input");
    while (true) {
        uint32_t nl;
        if (fread(&nl, 4, 1, f) != 1) break;
        std::string name(nl, '\0');
        if (fread(name.data(), 1, nl, f) != nl) throw std::runtime_error("truncated name");
        Arr a;
        uint64_t nb;
        if (fread(&a.kind, 1, 1, f) != 1 || fread(&nb, 8, 1, f) != 1) throw std::runtime_error("truncated header");
        a.bytes.resize(nb);
        if (nb && fread(a.bytes.data(), 1, nb, f) != nb) throw std::runtime_error("truncated data");
        out[name] = std::move(a);
    }
    fclose(f);
    return out;
}

static void write_arrays(const char *path, const Arrays &arrs) {
    FILE *f = fopen(path, "wb");
    if (!f) throw std::runtime_error("cannot open output");
    for (auto &kv : arrs) {
        uint32_t nl = (uint32_t)kv.first.size();
        uint64_t nb = kv.second.bytes.size();
        fwrite(&nl, 4, 1, f);
        fwrite(kv.first.data(), 1, nl, f);
        fwrite(&kv.second.kind, 1, 1, f);
        fwrite(&nb, 8, 1, f);
        fwrite(kv.second.bytes.data(), 1, nb, f);
    }
    fclose(f);
}

static const Arr &need(const Arrays &a, const char *name) {
    auto it = a.find(name);
    if (it == a.end()) throw std::runtime_error(std::string("missing array ") + name);
    return it->second;
}

static const Arr *opt(const Arrays &a, const char *name) {
    auto it = a.find(name);
    return it == a.end() ? nullptr : &it->second;
}

template <typename T> static std::vector<T> convert(const float *x, size_t n);
template <> std::vector<float> convert<float>(const float *x, size_t n) { return std::vector<float>(x, x + n); }
template <> std::vector<ax_f16> convert<ax_f16>(const float *x, size_t n) {
    std::vector<ax_f16> v(n);
    for (size_t i = 0; i < n; ++i) v[i].b = ax_f2h(x[i]);
    return v;
}
template <> std::vector<ax_bf16> convert<ax_bf16>(const float *x, size_t n) {
    std::vector<ax_bf16> v(n);
    for (size_t i = 0; i < n; ++i) v[i].b = ax_f2bf(x[i]);
    return v;
}

template <typename T> static Arr raw_arr(uint8_t kind, const std::vector<T> &v) {
    Arr a;
    a.kind = kind;
    a.bytes.resize(v.size() * sizeof(T));
    if (!v.empty()) memcpy(a.bytes.data(), v.data(), a.bytes.size());
    return a;
}

template <typename TX>
static void run_dwconv(const Arrays &in, Arrays &out) {
    const uint32_t *dm = need(in, "dims").as<uint32_t>(); // [B, W, D]
    const uint32_t B = dm[0], W = dm[1], D = dm[2];
    const float eps = need(in, "eps").as<float>()[0];
    const Arr &xa = need(in, "x");
    const Arr *wl = opt(in, "word_lens");
    const Arr &dw = need(in, "dw_weight");
    const Arr *db = opt(in, "dw_bias");
    const Arr *lg = opt(in, "local_gate");
    const Arr *rw = opt(in, "rms_weight");

    auto x = convert<TX>(xa.as<float>(), xa.len<float>());
    std::vector<float> y((size_t)B * W * D, -999.0f);
    candle_emu::launch(B * W, 1, 1, NLP_NT, NLP_NT * sizeof(float), [&]() {
        nlp_bidir_dwconv1d_norm_impl<TX>(
            x.data(),
            wl ? wl->as<ax_u32>() : nullptr,
            dw.as<float>(),
            db ? db->as<float>() : nullptr,
            lg ? lg->as<float>() : nullptr,
            rw ? rw->as<float>() : nullptr,
            y.data(),
            B, W, D, eps);
    });
    out["y"] = raw_arr(0, y);
}

static void run_q8_segpool(const Arrays &in, Arrays &out) {
    const uint32_t *dm = need(in, "dims").as<uint32_t>(); // [B, W, D, V, has_oov]
    const uint32_t B = dm[0], W = dm[1], D = dm[2], V = dm[3], has_oov = dm[4];
    const float *beta = need(in, "gate_beta").as<float>();
    const Arr &vq = need(in, "vocab_q8");
    const Arr &si = need(in, "sub_ids");
    const Arr &wp = need(in, "word_ptr");
    const Arr *sif = opt(in, "sif_weights");
    const Arr *sg = opt(in, "subword_gate");
    const Arr *wf = opt(in, "word_feats");
    const Arr *ov = opt(in, "oov_vec");
    const Arr *ocs = opt(in, "oov_char_scale");

    std::vector<float> y((size_t)B * W * D, -999.0f);
    candle_emu::launch(B * W, 1, 1, NLP_NT, NLP_NT * sizeof(float), [&]() {
        nlp_q8_sif_segpool_impl(
            vq.as<ax_u8>(),
            si.as<ax_u32>(),
            wp.as<ax_u32>(),
            sif ? sif->as<float>() : nullptr,
            sg ? sg->as<float>() : nullptr,
            wf ? wf->as<float>() : nullptr,
            ov ? ov->as<float>() : nullptr,
            ocs ? ocs->as<float>() : nullptr,
            beta[0], beta[1], beta[2], beta[3],
            y.data(),
            B, W, D, V, has_oov);
    });
    out["y"] = raw_arr(0, y);
}

static void run_hidden_segpool(const Arrays &in, Arrays &out) {
    const uint32_t *dm = need(in, "dims").as<uint32_t>(); // [B, W, S, D, prefix_len]
    const uint32_t B = dm[0], W = dm[1], S = dm[2], D = dm[3], prefix_len = dm[4];
    const Arr &ha = need(in, "hidden");
    const Arr &wp = need(in, "word_ptr");
    const Arr *sg = opt(in, "subword_gate");
    std::vector<float> y((size_t)B * W * D, -999.0f);
    candle_emu::launch(B * W, 1, 1, NLP_NT, NLP_NT * sizeof(float), [&]() {
        nlp_hidden_segpool_gate_impl<float>(
            ha.as<float>(),
            wp.as<ax_u32>(),
            sg ? sg->as<float>() : nullptr,
            y.data(),
            B, W, S, D, prefix_len);
    });
    out["y"] = raw_arr(0, y);
}

static void run_bank_top2_dense(const Arrays &in, Arrays &out) {
    const uint32_t *dm = need(in, "dims").as<uint32_t>(); // [M, V, K, check_cs, guard_top2]
    const uint32_t M = dm[0], V = dm[1], K = dm[2], check_cs = dm[3], guard_top2 = dm[4];
    const float *fp = need(in, "fparams").as<float>();
    const Arr &xa = need(in, "x");
    const Arr &wa = need(in, "w");
    const Arr *ba = opt(in, "bias");
    const Arr *ca = opt(in, "core_ids");
    const Arr *mua = opt(in, "mu_rest");

    const uint32_t n_tiles = (V + LM_DECODE_BN - 1) / LM_DECODE_BN;
    const uint32_t tiles_m = (M + 3) / 4;
    std::vector<ax_u32> part_stats((size_t)M * n_tiles * 7u, 0u);
    std::vector<ax_u32> out_packed((size_t)M * 7u, 0u);

    candle_emu::launch(n_tiles, tiles_m, 1, LM_NT, (4 * LM_DECODE_BN + LM_NT) * sizeof(float), [&]() {
        lm_bank_top2_stage1_impl<float>(
            xa.as<float>(), wa.as<float>(), ba ? ba->as<float>() : nullptr,
            part_stats.data(), M, V, K, n_tiles);
    });
    candle_emu::launch(M, 1, 1, LM_NT, 9 * LM_NT * sizeof(float), [&]() {
        lm_bank_top2_stage2_cs_impl<float>(
            part_stats.data(),
            ca ? ca->as<ax_u32>() : nullptr,
            xa.as<float>(),
            mua ? mua->as<float>() : nullptr,
            fp[0], fp[1],
            out_packed.data(), M, n_tiles, V, K, check_cs, guard_top2);
    });
    out["packed"] = raw_arr(1, out_packed);
}

static void run_bank_top2_logits(const Arrays &in, Arrays &out) {
    const uint32_t *dm = need(in, "dims").as<uint32_t>(); // [M, V, K, check_cs, guard_top2, stride]
    const uint32_t M = dm[0], V = dm[1], K = dm[2], check_cs = dm[3], guard_top2 = dm[4], stride = dm[5];
    const float *fp = need(in, "fparams").as<float>();
    const Arr &la = need(in, "sub_logits");
    const Arr *ha = opt(in, "hidden");
    const Arr *ca = opt(in, "core_ids");
    const Arr *mua = opt(in, "mu_rest");

    std::vector<ax_u32> out_packed((size_t)M * 7u, 0u);
    candle_emu::launch(M, 1, 1, LM_NT, 9 * LM_NT * sizeof(float), [&]() {
        lm_bank_top2_cs_logits_impl<float, float>(
            la.as<float>(), stride,
            ca ? ca->as<ax_u32>() : nullptr,
            ha ? ha->as<float>() : nullptr,
            mua ? mua->as<float>() : nullptr,
            fp[0], fp[1],
            out_packed.data(), M, V, K, check_cs, guard_top2);
    });
    out["packed"] = raw_arr(1, out_packed);
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <in.bin> <out.bin>\n", argv[0]);
        return 2;
    }
    Arrays in = read_arrays(argv[1]);
    Arrays out;
    const Arr &op_arr = need(in, "op");
    std::string op(reinterpret_cast<const char *>(op_arr.bytes.data()), op_arr.bytes.size());
    const Arr *dt_arr = opt(in, "dtype");
    uint32_t dt = dt_arr ? dt_arr->as<uint32_t>()[0] : 0u;

    if (op == "dwconv") {
        if (dt == 0) run_dwconv<float>(in, out);
        else if (dt == 1) run_dwconv<ax_f16>(in, out);
        else run_dwconv<ax_bf16>(in, out);
    } else if (op == "q8_segpool") {
        run_q8_segpool(in, out);
    } else if (op == "hidden_segpool") {
        run_hidden_segpool(in, out);
    } else if (op == "bank_top2_dense") {
        run_bank_top2_dense(in, out);
    } else if (op == "bank_top2_logits") {
        run_bank_top2_logits(in, out);
    } else {
        throw std::runtime_error("unknown op: " + op);
    }

    write_arrays(argv[2], out);
    return 0;
}
