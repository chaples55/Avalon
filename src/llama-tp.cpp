// tensor-parallel decode (plan T2) - see TP-DESIGN.md for the slice spec (transcribed from
// Strata-rdna3 src/core/tp.cpp) and the load-order architecture.
//
// Two-model design: each model instance loads with params.tp_rank = r. Rank-local hparams make
// the arch tensor shapes rank-local; the weight metadata is transformed to match. Contiguous
// slice families are re-pointed at their byte range in the pack; multi-segment (qkv/conv/gate)
// and column-slice families (out/ssm_out/down_shexp, 1-D vectors) load a contiguous block and
// are gathered into place after load_all_data.

#include "llama-tp.h"
#include "llama-impl.h"
#include "llama-model-loader.h"

#include "ggml.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <vector>

namespace {

struct Range { int64_t begin; int64_t count; };

struct Geometry {
    int64_t K, V, S;    // ssm k-heads, v-heads, state size (full)
    int64_t H, HK, HD;  // attn heads, kv heads, head dim (full)
    int64_t FF;         // shared-expert FFN (full)
    int64_t kb, ke;     // this rank's k-head range
    int     rank;
    int     nranks;
};

Geometry make_geometry(const llama_hparams & hp, int rank, int nranks, uint32_t il) {
    // hparams are already rank-local (halved): reconstruct the full counts
    Geometry g;
    g.K  = hp.ssm_n_group  * nranks;
    g.V  = hp.ssm_dt_rank  * nranks;
    g.S  = hp.ssm_d_state;
    g.H  = hp.n_head(il)    * nranks;
    g.HK = hp.n_head_kv(il) * nranks;
    g.HD = hp.n_embd_head_k(il);
    g.FF = (hp.n_ff_shexp ? hp.n_ff_shexp : hp.n_ff(il)) * nranks;
    g.kb = rank * g.K / nranks;
    g.ke = (rank + 1) * g.K / nranks;
    g.rank = rank;
    g.nranks = nranks;
    return g;
}

// the rank's v-head ranges: per v-per-k group, the v-heads reading this rank's k-heads
std::vector<Range> v_heads(const Geometry & g) {
    std::vector<Range> v;
    for (int64_t j = 0; j < g.V / g.K; ++j) {
        v.push_back({ j * g.K + g.kb, g.ke - g.kb });
    }
    return v;
}

std::vector<Range> scale(const std::vector<Range> & r, int64_t per) {
    std::vector<Range> o;
    for (const auto & x : r) {
        o.push_back({ x.begin * per, x.count * per });
    }
    return o;
}

// GDN q|k|v packed rows: [q: K*S][k: K*S][v: V*S]
std::vector<Range> qkv_rows(const Geometry & g) {
    std::vector<Range> r;
    r.push_back({ g.kb * g.S, (g.ke - g.kb) * g.S });
    r.push_back({ g.K * g.S + g.kb * g.S, (g.ke - g.kb) * g.S });
    for (const auto & vh : v_heads(g)) {
        r.push_back({ 2 * g.K * g.S + vh.begin * g.S, vh.count * g.S });
    }
    return r;
}

enum Mode { ROWS, COLS };

struct Plan {
    Mode    mode;
    int64_t orig_offs;   // file offset of the FULL tensor
    int64_t full_bytes;  // bytes of the FULL tensor
    int64_t rb_full;     // row bytes of the full tensor
    int64_t rb_dst;      // row bytes of the slice tensor
    std::vector<Range> ranges;
};

std::map<std::string, Plan> g_plans;

int64_t row_bytes_of(const ggml_tensor * t) {
    const int64_t blck = ggml_blck_size(t->type);
    return t->ne[0] / blck * ggml_type_size(t->type);
}

bool merge_contiguous(const std::vector<Range> & r, Range * out) {
    Range c = r[0];
    for (size_t i = 1; i < r.size(); ++i) {
        if (r[i].begin != c.begin + c.count) {
            return false;
        }
        c.count += r[i].count;
    }
    *out = c;
    return true;
}

int64_t total_count(const std::vector<Range> & r) {
    int64_t n = 0;
    for (const auto & x : r) {
        n += x.count;
    }
    return n;
}

// classify a "blk.N.<attr>" tensor; returns the slice ranges on the sliced axis (empty =
// replicated). ROWS slices ne1, COLS slices ne0 (1-D tensors slice ne0 as COLS too)
std::vector<Range> family_ranges(const std::string & name, bool is_gdn,
                                 const Geometry & g, Mode * mode) {
    auto ends = [&](const char * s) {
        const size_t n = strlen(s);
        return name.size() >= n && name.compare(name.size() - n, n, s) == 0;
    };

    if (is_gdn) {
        if (ends("attn_qkv.weight"))   { *mode = ROWS; return qkv_rows(g); }
        if (ends("attn_gate.weight"))  { *mode = ROWS; return scale(v_heads(g), g.S); }
        if (ends("ssm_conv1d.weight")) { *mode = ROWS; return qkv_rows(g); }
        if (ends("ssm_alpha.weight"))  { *mode = ROWS; return v_heads(g); }
        if (ends("ssm_beta.weight"))   { *mode = ROWS; return v_heads(g); }
        if (ends("ssm_dt.bias"))       { *mode = COLS; return v_heads(g); }
        if (ends("ssm_a"))             { *mode = COLS; return v_heads(g); }
        if (ends("ssm_out.weight"))    { *mode = COLS; return scale(v_heads(g), g.S); }
        return {};   // GDN norms, PLE, hc_*: replicated
    }

    if (ends("attn_q.weight"))     { *mode = ROWS; return { { g.rank * (g.H/2) * g.HD * 2, (g.H/2) * g.HD * 2 } }; }
    if (ends("attn_k.weight"))     { *mode = ROWS; return { { g.rank * (g.HK/2) * g.HD,    (g.HK/2) * g.HD } }; }
    if (ends("attn_v.weight"))     { *mode = ROWS; return { { g.rank * (g.HK/2) * g.HD,    (g.HK/2) * g.HD } }; }
    if (ends("attn_output.weight")) { *mode = COLS; return { { g.rank * (g.H/2) * g.HD,    (g.H/2) * g.HD } }; }
    if (ends("ffn_gate_shexp.weight")) { *mode = ROWS; return { { g.rank * g.FF/2, g.FF/2 } }; }
    if (ends("ffn_up_shexp.weight"))   { *mode = ROWS; return { { g.rank * g.FF/2, g.FF/2 } }; }
    if (ends("ffn_down_shexp.weight")) { *mode = COLS; return { { g.rank * g.FF/2, g.FF/2 } }; }
    return {};   // norms, router, indexer, hc_*: replicated; *_exps: host-cached
}

}  // namespace

bool llama_tp_localize_hparams(llama_hparams & hp, int rank, int nranks, std::string & err) {
    auto even = [&](int64_t n, const char * what) {
        if (n % nranks) {
            err = std::string(what) + " (" + std::to_string(n) + ") does not divide by " + std::to_string(nranks);
            return false;
        }
        return true;
    };
    if (hp.ssm_n_group % nranks) { err = "ssm_n_group does not divide by the cards"; return false; }
    if (hp.ssm_dt_rank % hp.ssm_n_group) { err = "ssm_dt_rank is not a multiple of ssm_n_group"; return false; }
    if (hp.ssm_n_group / nranks == 0) { err = "ssm_n_group too small to split"; return false; }
    if (hp.n_ff_shexp && hp.n_ff_shexp % nranks) {
        err = "n_ff_shexp does not divide by the cards"; return false;
    }

    const uint32_t nl = hp.n_layer();
    for (uint32_t il = 0; il < nl; ++il) {
        if (hp.n_head_arr[il] % nranks || hp.n_head_kv_arr[il] % nranks) {
            err = "layer " + std::to_string(il) + " heads do not divide by the cards"; return false;
        }
        hp.n_head_arr[il]    /= nranks;
        hp.n_head_kv_arr[il] /= nranks;
    }
    hp.ssm_n_group /= nranks;
    hp.ssm_dt_rank /= nranks;
    if (hp.n_ff_shexp) {
        hp.n_ff_shexp /= nranks;
    }
    return true;
}

bool llama_tp_transform_weights(llama_model_loader & ml, int rank, int nranks,
                                const llama_hparams & hp, std::string & err) {
    g_plans.clear();

    for (auto & [name, w] : ml.weights_map) {
        int il = -1;
        if (sscanf(name.c_str(), "blk.%d.", &il) != 1) {
            continue;
        }
        const Geometry g = make_geometry(hp, rank, nranks, (uint32_t) il);
        ggml_tensor * mt = w.tensor;   // metadata tensor (full shape, not yet allocated)
        Mode mode = ROWS;
        const std::vector<Range> r = family_ranges(name, hp.is_recr(il), g, &mode);
        if (r.empty()) {
            continue;
        }
        const int64_t blck = ggml_blck_size(mt->type);

        if (mode == ROWS) {
            const int64_t total = mt->ne[1];
            int64_t hi = 0;
            for (const auto & x : r) {
                if (x.begin < 0 || x.begin + x.count > total) {
                    err = name + ": row slice out of bounds"; return false;
                }
                hi = x.begin + x.count;
            }
            const int64_t rb = row_bytes_of(mt);
            Range c;
            if (merge_contiguous(r, &c) && c.begin + c.count <= total) {
                w.offs += c.begin * rb;
                mt->ne[1] = c.count;
            } else {
                Plan p; p.mode = ROWS; p.orig_offs = w.offs; p.full_bytes = total * rb;
                p.rb_full = rb; p.rb_dst = rb; p.ranges = r;
                g_plans[name] = p;
                w.offs += r[0].begin * rb;
                mt->ne[1] = total_count(r);
            }
        } else {
            for (const auto & x : r) {
                if (x.begin % blck || x.count % blck) {
                    err = name + ": column slice cuts a quant block"; return false;
                }
            }
            const int64_t n0 = total_count(r);
            if (n0 % blck) {
                err = name + ": slice width is not block aligned"; return false;
            }
            const int64_t rb_full = row_bytes_of(mt);
            const int64_t rb_dst  = n0 / blck * ggml_type_size(mt->type);
            Plan p; p.mode = COLS; p.orig_offs = w.offs; p.full_bytes = mt->ne[1] * rb_full;
            p.rb_full = rb_full; p.rb_dst = rb_dst; p.ranges = r;
            g_plans[name] = p;
            mt->ne[0] = n0;
        }
    }
    return true;
}

void llama_tp_gather(llama_model_loader & ml, std::string & err) {
    if (g_plans.empty()) {
        return;
    }
    for (const auto & [name, p] : g_plans) {
        auto it = ml.weights_map.find(name);
        if (it == ml.weights_map.end()) {
            continue;   // tensor not required by the arch
        }
        const auto & w = it->second;
        ggml_tensor * t = w.tensor;

        const int64_t n_rows   = t->ne[1];
        const int64_t n_bytes  = ggml_nbytes(t);
        std::vector<uint8_t> dst(n_bytes);
        std::vector<uint8_t> full(p.full_bytes);
        if (!ml.load_data_range(w, p.orig_offs, p.full_bytes, full.data())) {
            err = "tp gather: read failed for " + name; return;
        }
        const uint8_t * f = full.data();

        if (p.mode == ROWS) {
            int64_t done = 0;
            size_t seg = 0;
            for (int64_t i = 0; i < n_rows; ++i) {
                while (seg + 1 < p.ranges.size() && i >= done + p.ranges[seg].count) {
                    done += p.ranges[seg].count;
                    ++seg;
                }
                const int64_t src_row = p.ranges[seg].begin + (i - done);
                memcpy(dst.data() + i * p.rb_dst, f + src_row * p.rb_full, p.rb_dst);
            }
        } else {
            const int64_t blck = ggml_blck_size(t->type);
            for (int64_t i = 0; i < n_rows; ++i) {
                int64_t d0 = 0;
                for (const auto & x : p.ranges) {
                    memcpy(dst.data() + i * p.rb_dst + d0,
                           f + i * p.rb_full + x.begin / blck * ggml_type_size(t->type),
                           x.count / blck * ggml_type_size(t->type));
                    d0 += x.count / blck * ggml_type_size(t->type);
                }
            }
        }

        ggml_backend_buffer_t buf = t->buffer;
        if (buf == nullptr) {
            err = "tp gather: " + name + " has no buffer"; return;
        }
        ggml_backend_tensor_set(t, dst.data(), 0, n_bytes);
    }
    g_plans.clear();
}
