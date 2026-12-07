// llama-tp.cpp — tensor-parallel weight slicing for qwen4exp (plan T2).
//
// The pack loads exactly as in single-GPU production: full metadata tensors, mmap views
// intact, the loader's buffer-span logic untouched. AFTER load_all_data we slice in place:
// contiguous row slices become pointer surgery on the mapping view (zero copy), and
// multi-segment / column families are gathered into a private buffer detached from the
// mapping. Finally the hparams are localized so the graph and KV cache see rank-local
// geometry. Routed experts, router, hc_*, norms, indexer and PLE stay full (replicated).
#include "llama-tp.h"

#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <string>

// ---- T3 rank state (defined here so post_load can set them) ----
static thread_local int g_tp_rank = -1;
static int g_tp_nranks = 0;

extern "C" int llama_tp_get_rank(void) { return g_tp_rank; }
extern "C" void llama_tp_set_rank(int r) { g_tp_rank = r; }

#include "llama-model.h"
#include "llama-model-loader.h"
#include "llama-hparams.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <atomic>
#include <mutex>
#include <unordered_map>

static std::mutex g_tp_share_mu;
static void *     g_tp_ple_data  = nullptr;
static size_t     g_tp_ple_bytes = 0;
struct tp_shared_buf { void * data; size_t bytes; };
static std::unordered_map<std::string, tp_shared_buf> g_tp_shared_experts;
static std::atomic<bool> g_tp_rank0_host_experts{false};

extern "C" void llama_tp_share_ple_set(void * data, size_t bytes) {
    std::lock_guard<std::mutex> lk(g_tp_share_mu);
    if (data && bytes > 0) {
        g_tp_ple_data  = data;
        g_tp_ple_bytes = bytes;
    }
}
extern "C" void * llama_tp_share_ple_get(size_t bytes) {
    std::lock_guard<std::mutex> lk(g_tp_share_mu);
    return (g_tp_ple_data && g_tp_ple_bytes == bytes) ? g_tp_ple_data : nullptr;
}
extern "C" bool llama_tp_expert_split_on(void) {
    static const bool on = [] {
        const char * tp = getenv("LLAMA_TP");
        if (!tp || atoi(tp) == 0) return false;
        const char * es = getenv("LLAMA_TP_EXPERT_SPLIT");
        if (es && atoi(es) == 0) return false;
        const char * cm = getenv("GGML_CUDA_MOE_CACHE_MODE");
        if (cm && (strcmp(cm, "off") == 0 || strcmp(cm, "0") == 0)) return false;
        return true;
    }();
    return on && g_tp_rank0_host_experts.load(std::memory_order_relaxed);
}
extern "C" bool llama_tp_vocab_split_on(void) {
    static const bool on = [] {
        const char * tp = getenv("LLAMA_TP");
        if (!tp || atoi(tp) == 0) return false;
        const char * vs = getenv("LLAMA_TP_VOCAB_SPLIT");
        if (vs && atoi(vs) == 0) return false;
        return true;
    }();
    return on;
}

namespace {

enum Mode { NONE, ROWS, COLS };

struct Range {
    int64_t begin;   // elements along the sliced axis in the FULL tensor
    int64_t count;
};

struct Geometry {
    int64_t rank;
    int64_t nr;
    int64_t K;       // full SSM group count
    int64_t V;       // full SSM v-head count (dt_rank)
    int64_t S;       // SSM state size
    int64_t H;       // full attention heads (per layer)
    int64_t HK;      // full kv heads (per layer)
    int64_t HD;      // head dim (per layer)
    int64_t FF;      // full shared-expert FFN size
};

int64_t row_bytes_of(const ggml_tensor * t) {
    return ggml_row_size(t->type, t->ne[0]);
}

bool ends_with(const std::string & s, const char * suf) {
    const size_t n = strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

// v-heads owned by this rank, in units of `per_head` elements per v-head
// (S for row/column blocks of state-sized data, 1 for per-head scalars).
// A v-head H reads k-head H % K (the GDN kernel). This rank holds k-heads [kb, kb+own),
// so it holds every v-head with that remainder: the V/K ranges j*K + kb, in that order.
// Local v-head h then reads local k-head h % own, which is what the kernel does after
// the head count is halved.
std::vector<Range> v_head_ranges(const Geometry & g, int64_t per_head) {
    const int64_t G   = g.V / g.K;        // v-heads per k-head
    const int64_t own = g.K / g.nr;
    const int64_t kb  = g.rank * own;
    std::vector<Range> v;
    for (int64_t j = 0; j < G; ++j) {
        v.push_back({ (j * g.K + kb) * per_head, own * per_head });
    }
    return v;
}

std::vector<Range> qkv_rows(const Geometry & g) {
    const int64_t own = g.K / g.nr;
    const int64_t kb = g.rank * own;
    std::vector<Range> r;
    r.push_back({ kb * g.S, own * g.S });                       // q rows
    r.push_back({ g.K * g.S + kb * g.S, own * g.S });           // k rows
    const int64_t v0 = 2 * g.K * g.S;
    for (const auto & x : v_head_ranges(g, g.S)) {              // v rows, strided by k-head
        r.push_back({ v0 + x.begin, x.count });
    }
    return r;
}

int64_t total_count(const std::vector<Range> & r) {
    int64_t n = 0;
    for (const auto & x : r) {
        n += x.count;
    }
    return n;
}

// classify a weight. mode != NONE means the tensor must be sliced; full_axis is the
// expected FULL length along the sliced axis (validated against the loaded tensor).
std::vector<Range> ranges_for(const std::string & name, const Geometry & g, Mode & mode, int64_t & full_axis) {
    const int64_t own_h  = g.H  / g.nr;
    const int64_t own_hk = g.HK / g.nr;

    if (ends_with(name, "attn_qkv.weight") || ends_with(name, "ssm_conv1d.weight")) {
        mode = ROWS; full_axis = 2 * g.K * g.S + g.V * g.S; return qkv_rows(g);
    }
    if (ends_with(name, "attn_gate.weight")) {
        mode = ROWS; full_axis = g.V * g.S; return v_head_ranges(g, g.S);
    }
    if (ends_with(name, "ssm_alpha.weight") || ends_with(name, "ssm_beta.weight")) {
        mode = ROWS; full_axis = g.V; return v_head_ranges(g, 1);
    }
    if (ends_with(name, "ssm_dt.bias") || ends_with(name, "ssm_a")) {
        mode = COLS; full_axis = g.V; return v_head_ranges(g, 1);
    }
    if (ends_with(name, "ssm_out.weight")) {
        mode = COLS; full_axis = g.V * g.S; return v_head_ranges(g, g.S);
    }
    // wq holds [q|gate] interleaved per head, so a head block slices as one contiguous run
    if (ends_with(name, "attn_q.weight")) {
        mode = ROWS; full_axis = 2 * g.H * g.HD;
        return { { g.rank * own_h * 2 * g.HD, own_h * 2 * g.HD } };
    }
    if (ends_with(name, "attn_k.weight") || ends_with(name, "attn_v.weight")) {
        mode = ROWS; full_axis = g.HK * g.HD; return { { g.rank * own_hk * g.HD, own_hk * g.HD } };
    }
    if (ends_with(name, "attn_output.weight")) {
        mode = COLS; full_axis = g.H * g.HD; return { { g.rank * own_h * g.HD, own_h * g.HD } };
    }
    if (ends_with(name, "ffn_gate_shexp.weight") || ends_with(name, "ffn_up_shexp.weight")) {
        mode = ROWS; full_axis = g.FF; return { { g.rank * g.FF / g.nr, g.FF / g.nr } };
    }
    if (ends_with(name, "ffn_down_shexp.weight")) {
        mode = COLS; full_axis = g.FF; return { { g.rank * g.FF / g.nr, g.FF / g.nr } };
    }
    mode = NONE; full_axis = 0; return {};
}

void fix_nb(ggml_tensor * t) {
    t->nb[0] = ggml_type_size(t->type);
    t->nb[1] = ggml_row_size(t->type, t->ne[0]);
    t->nb[2] = t->nb[1] * t->ne[1];
    t->nb[3] = t->nb[2] * t->ne[2];
}

// a private buffer to hold a gathered slice: host mappings go to plain CPU memory,
// device tensors keep their device buffer type
ggml_backend_buffer_t alloc_private(const ggml_tensor * t, size_t bytes, ggml_backend_dev_t fallback_dev) {
    ggml_backend_buffer_type_t buft = t->buffer ? ggml_backend_buffer_get_type(t->buffer) : nullptr;
    if (buft == nullptr || ggml_backend_buft_is_host(buft)) {
        // lazy tensors have no buffer yet; give the slice a real one on this rank's compute device
        ggml_backend_dev_t dev = fallback_dev ? fallback_dev : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!dev) {
            dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        }
        buft = ggml_backend_dev_buffer_type(dev);
    }
    return ggml_backend_buft_alloc_buffer(buft, bytes);
}

void detach_into(ggml_tensor * t, ggml_backend_buffer_t nb, const uint8_t * src, size_t bytes) {
    t->buffer = nb;
    t->data = (uint8_t *) ggml_backend_buffer_get_base(nb);
    ggml_backend_tensor_set(t, src, 0, bytes);
}

void apply_rows(const std::string & name, ggml_tensor * t, const llama_model_loader::llama_tensor_weight & w,
                llama_model_loader & ml, const std::vector<Range> & ranges, ggml_backend_dev_t fallback_dev, std::string & err) {
    const int64_t rb = row_bytes_of(t);
    const int64_t total = total_count(ranges);
    if (ml.no_alloc) {
        t->ne[1] = total;
        fix_nb(t);
        return;
    }
    if (ranges.size() == 1) {
        // contiguous slice: re-point the mapping view, no copy
        t->data = (uint8_t *) t->data + ranges[0].begin * rb;
        t->ne[1] = ranges[0].count;
        fix_nb(t);
        return;
    }
    const int64_t full_bytes = t->ne[1] * rb;
    const int64_t dst_bytes = total * rb;
    // read the full tensor straight from the shard file: the mmap span may not cover this
    // tensor (MoE CPU overrides shrink the mapped ranges), so the mapping pointer is not safe
    std::vector<uint8_t> full(full_bytes);
    ml.files[w.idx]->seek(w.offs, SEEK_SET);
    ml.files[w.idx]->read_raw_unsafe(full.data(), full_bytes);
    const uint8_t * fsrc = full.data();
    std::vector<uint8_t> dst(dst_bytes);
    int64_t i = 0;
    for (const auto & r : ranges) {
        memcpy(dst.data() + i * rb, fsrc + r.begin * rb, r.count * rb);
        i += r.count;
    }
    if (t->buffer && !ggml_backend_buffer_is_host(t->buffer) && dst_bytes <= (size_t) full_bytes) {
        ggml_backend_tensor_set(t, dst.data(), 0, dst_bytes);
    } else {
        ggml_backend_buffer_t nb = alloc_private(t, dst_bytes, fallback_dev);
        if (!nb) {
            err = "tp: alloc failed for " + name;
            return;
        }
        detach_into(t, nb, dst.data(), dst_bytes);
    }
    t->ne[1] = total;
    fix_nb(t);
}

void apply_cols(const std::string & name, ggml_tensor * t, const llama_model_loader::llama_tensor_weight & w,
                llama_model_loader & ml, const std::vector<Range> & ranges, ggml_backend_dev_t fallback_dev, std::string & err) {
    const int64_t rb_full = row_bytes_of(t);
    const int64_t ne1 = t->ne[1];
    const int64_t total = total_count(ranges);
    if (ml.no_alloc) {
        t->ne[0] = total;
        fix_nb(t);
        return;
    }
    const int64_t blk = ggml_blck_size(t->type);
    const int64_t ts  = ggml_type_size(t->type);
    const int64_t full_bytes = ne1 * rb_full;
    const int64_t dst_bytes = ne1 * total / blk * ts;
    // read the full tensor straight from the shard file: the mmap span may not cover this
    // tensor (MoE CPU overrides shrink the mapped ranges), so the mapping pointer is not safe
    std::vector<uint8_t> full(full_bytes);
    ml.files[w.idx]->seek(w.offs, SEEK_SET);
    ml.files[w.idx]->read_raw_unsafe(full.data(), full_bytes);
    const uint8_t * fsrc = full.data();
    std::vector<uint8_t> dst(dst_bytes);
    const int64_t rb_dst = total / blk * ts;
    for (int64_t i = 0; i < ne1; ++i) {
        int64_t d0 = 0;
        for (const auto & r : ranges) {
            memcpy(dst.data() + i * rb_dst + d0,
                   fsrc + i * rb_full + r.begin / blk * ts,
                   r.count / blk * ts);
            d0 += r.count / blk * ts;
        }
    }
    if (t->buffer && !ggml_backend_buffer_is_host(t->buffer) && dst_bytes <= (size_t) full_bytes) {
        ggml_backend_tensor_set(t, dst.data(), 0, dst_bytes);
    } else {
        ggml_backend_buffer_t nb = alloc_private(t, dst_bytes, fallback_dev);
        if (!nb) {
            err = "tp: alloc failed for " + name;
            return;
        }
        detach_into(t, nb, dst.data(), dst_bytes);
    }
    t->ne[0] = total;
    fix_nb(t);
}

bool localize(llama_hparams & hp, int nr, std::string & err) {
    auto even = [&](uint32_t n, const char * what) -> bool {
        if (n % nr) {
            err = std::string(what) + " does not divide by the cards";
            return false;
        }
        return true;
    };
    if (!even(hp.ssm_n_group, "ssm_n_group")) return false;
    if (hp.ssm_dt_rank % hp.ssm_n_group) { err = "ssm_dt_rank is not a multiple of ssm_n_group"; return false; }
    if (hp.ssm_n_group / nr == 0) { err = "ssm_n_group too small to split"; return false; }
    if (hp.n_ff_shexp && hp.n_ff_shexp % nr) { err = "n_ff_shexp does not divide by the cards"; return false; }

    const uint32_t nl = hp.n_layer() + (llama_tp_draft_on() ? hp.n_layer_nextn : 0);
    for (uint32_t il = 0; il < nl; ++il) {
        if (hp.n_head_arr[il] % nr || hp.n_head_kv_arr[il] % nr) {
            err = "layer " + std::to_string(il) + " heads do not divide by the cards";
            return false;
        }
        hp.n_head_arr[il]    /= nr;
        hp.n_head_kv_arr[il] /= nr;
    }
    hp.ssm_n_group /= nr;
    hp.ssm_dt_rank /= nr;
    hp.ssm_d_inner /= nr;   // derived at load time from v_heads * state_size
    if (hp.n_ff_shexp) {
        hp.n_ff_shexp /= nr;
    }
    return true;
}

} // namespace

bool llama_tp_post_load(llama_model_base & model, llama_model_loader & ml,
                        int rank, int nranks, std::string & err) {
    // still exchange: NO_SLICE is a bisect (both ranks hold full weights, the sum should double)
    if (getenv("LLAMA_TP_NO_SLICE")) {
        g_tp_nranks = nranks;
        return true;
    }
    if (nranks <= 1 || rank < 0 || rank >= nranks) {
        err = "tp: invalid rank";
        return false;
    }
    g_tp_nranks = nranks;

    llama_hparams & hp = model.hparams;   // still FULL here

    if (getenv("TP_DUMP")) {
        FILE * df = fopen("/root/tp-test/full.tsv", "w");
        if (df) {
            fprintf(df, "K\t%u\n", hp.ssm_n_group);
            fprintf(df, "V\t%u\n", hp.ssm_dt_rank);
            fprintf(df, "S\t%u\n", hp.ssm_d_state);
            fprintf(df, "FF\t%u\n", hp.n_ff_shexp);
            fprintf(df, "HD\t%u\n", hp.n_embd_head_k(0));
            fprintf(df, "NL\t%u\n", hp.n_layer());
            for (uint32_t il = 0; il < hp.n_layer(); ++il) {
                fprintf(df, "H\t%u\t%u\n", il, hp.n_head(il));
            }
            std::map<uint32_t, uint64_t> min_offs;
            for (auto & [name, w] : ml.weights_map) {
                auto it = min_offs.find(w.idx);
                if (it == min_offs.end() || w.offs < it->second) min_offs[w.idx] = w.offs;
            }
            for (auto & [idx, off] : min_offs) {
                fprintf(df, "D\t%u\t%lu\n", idx, (unsigned long) off);
            }
            for (auto & [name, w] : ml.weights_map) {
                const ggml_tensor * t = w.tensor;
                if (!t) continue;
                fprintf(df, "T\t%s\t%u\t%lu\t%ld\t%ld\t%ld\t%ld\t%d\t%ld\t%ld\n",
                        name.c_str(), w.idx, (unsigned long) w.offs,
                        (long) t->ne[0], (long) t->ne[1], (long) t->ne[2], (long) t->ne[3],
                        (int) t->type, (long) ggml_type_size(t->type), (long) ggml_blck_size(t->type));
            }
            fclose(df);
        }
    }

    const auto & tmap = llama_internal_get_tensor_map((const llama_model *) &model);

    // T4 shared host RAM: rank 0 publishes its host-backed routed-expert addresses; rank 1 points
    // straight at them so both GPUs DMA from one 48.6 GiB pinned host copy (0 extra RAM, 0 extra disk I/O).
    if (!ml.no_alloc) {
        std::lock_guard<std::mutex> lk(g_tp_share_mu);
        size_t n_shared = 0;
        for (auto & [name, t] : tmap) {
            if (!t || !t->data || !t->buffer || !ggml_backend_buffer_is_host(t->buffer)) {
                continue;
            }
            const bool is_exp = (name.find("ffn_exps_packed") != std::string::npos) ||
                                (name.find("_exps.") != std::string::npos);
            if (!is_exp) {
                continue;
            }
            const size_t nb = ggml_nbytes(t);
            if (rank == 0) {
                g_tp_shared_experts[name] = { t->data, nb };
                n_shared++;
            } else {
                auto it = g_tp_shared_experts.find(name);
                if (it != g_tp_shared_experts.end() && it->second.bytes == nb && it->second.data) {
                    t->data = it->second.data;
                    n_shared++;
                }
            }
        }
        if (rank == 0) {
            g_tp_rank0_host_experts.store(n_shared > 0, std::memory_order_relaxed);
        }
        if (n_shared > 0) {
            fprintf(stderr, "tp: rank %d %s %zu host-backed expert tensors\n",
                    rank, rank == 0 ? "published" : "shared", n_shared);
        }
    }

    if (llama_tp_vocab_split_on()) {
        ggml_tensor * t_out  = nullptr;
        ggml_tensor * t_embd = nullptr;
        for (const auto & kv : tmap) {
            if (kv.first == "output.weight") {
                t_out = kv.second;
            } else if (kv.first == "token_embd.weight") {
                t_embd = kv.second;
            }
        }
        if (t_out != nullptr && t_out != t_embd && t_out->ne[1] >= 1024 && (t_out->ne[1] % nranks == 0)) {
            const auto wit_out = ml.weights_map.find("output.weight");
            if (wit_out != ml.weights_map.end()) {
                const int64_t half_v = t_out->ne[1] / nranks;
                std::vector<Range> ranges = { { rank * half_v, half_v } };
                ggml_backend_dev_t fallback_dev = model.devices.empty() ? nullptr : model.devices[0].dev;
                apply_rows("output.weight", t_out, wit_out->second, ml, ranges, fallback_dev, err);
                if (!err.empty()) {
                    return false;
                }
                fprintf(stderr, "tp: rank %d sliced output.weight rows [%lld, %lld) (%lld/%lld)\n",
                        rank, (long long)(rank * half_v), (long long)((rank + 1) * half_v),
                        (long long) half_v, (long long)(half_v * nranks));
            }
        }
    }

    for (auto & [name, t] : tmap) {
        int il = -1;
        if (sscanf(name.c_str(), "blk.%d.", &il) != 1) {
            continue;
        }
        if (t == nullptr) {
            continue;
        }
        const auto wit = ml.weights_map.find(name);
        if (wit == ml.weights_map.end()) {
            continue;
        }
        const auto & w = wit->second;
        Geometry g;
        g.rank = rank; g.nr = nranks;
        g.K  = hp.ssm_n_group;
        g.V  = hp.ssm_dt_rank;
        g.S  = hp.ssm_d_state;
        g.H  = hp.n_head(il);
        g.HK = hp.n_head_kv(il);
        g.HD = hp.n_embd_head_k(il);
        g.FF = hp.n_ff_shexp ? hp.n_ff_shexp : hp.n_ff(il);
        if (g.K == 0 || g.V == 0 || g.S == 0) {
            continue;
        }

        Mode mode = NONE;
        int64_t full_axis = 0;
        std::vector<Range> ranges = ranges_for(name, g, mode, full_axis);
        if (mode == NONE) {
            if (getenv("LLAMA_TP_TRACE") && name.find("blk.3.") == 0) {
                fprintf(stderr, "TPSKIP %s\n", name.c_str()); fflush(stderr);
            }
            continue;
        }
        if (getenv("LLAMA_TP_TRACE") && name.find("blk.3.") == 0) {
            fprintf(stderr, "TPSLICE %s mode=%d axis_full=%ld\n", name.c_str(), (int) mode, (long) full_axis); fflush(stderr);
        }

        const int64_t axis = (mode == ROWS) ? t->ne[1] : t->ne[0];
        if (axis != full_axis) {
            err = "tp: " + name + " axis " + std::to_string(axis) + " != expected " + std::to_string(full_axis);
            return false;
        }

        ggml_backend_dev_t fallback_dev = model.devices.empty() ? nullptr : model.devices[0].dev;
        if (mode == ROWS) {
            apply_rows(name, t, w, ml, ranges, fallback_dev, err);
        } else {
            apply_cols(name, t, w, ml, ranges, fallback_dev, err);
        }
        if (!err.empty()) {
            return false;
        }
    }

    if (getenv("LLAMA_TP_DUMP")) {
        FILE * df = fopen(("/root/tp-shapes-" + std::to_string(rank) + ".txt").c_str(), "w");
        if (df) {
            const auto & tmapd = llama_internal_get_tensor_map((const llama_model *) &model);
            for (auto & [name, t] : tmapd) {
                if (!t) continue;
                std::string s(name);
                if (!(s.find("blk.0.") == 0 || s.find("blk.1.") == 0 || s.find("blk.3.") == 0)) continue;
                if (s.find("attn_q.") != std::string::npos || s.find("attn_k.") != std::string::npos ||
                    s.find("attn_v.") != std::string::npos ||
                    s.find("attn_output.") != std::string::npos ||
                    s.find("_shexp.weight") != std::string::npos ||
                    s.find("ssm_in_proj.") != std::string::npos ||
                    s.find("ssm_out.") != std::string::npos || s.find("ssm_conv1d.") != std::string::npos) {
                    fprintf(df, "%-36s ne=[%ld,%ld,%ld,%ld]\n", s.c_str(),
                            (long) t->ne[0], (long) t->ne[1], (long) t->ne[2], (long) t->ne[3]);
                }
            }
            fclose(df);
        }
    }
    return localize(hp, nranks, err);
}

// ---- T3: exchange (the memory belongs to the CUDA/HIP backend, ggml_backend_cuda_tp_*) ----
static int tp_nmax() {
    static const int v = [] {
        const char * e = getenv("GGML_TP_NMAX");
        int n = e ? atoi(e) : 4096;
        return n < 256 ? 256 : (n > 16384 ? 16384 : n);
    }();
    return v;
}

ggml_tensor * llama_tp_wrap(struct ggml_context * ctx, struct ggml_tensor * cur, int64_t n_tokens) {
    GGML_UNUSED(n_tokens);
    if (g_tp_rank < 0 || g_tp_nranks != 2) {
        return cur;
    }
    // LLAMA_TP_NO_SUM=1 (bisect only): each rank keeps its own partial
    static const bool no_sum = getenv("LLAMA_TP_NO_SUM") && atoi(getenv("LLAMA_TP_NO_SUM")) != 0;
    if (no_sum) {
        return cur;
    }
    if (!ggml_backend_cuda_tp_init(cur->ne[0], tp_nmax())) {
        GGML_ABORT("tp: the exchange memory could not be allocated (or n_embd changed)");
    }
    if (!ggml_is_contiguous(cur)) {
        cur = ggml_cont(ctx, cur);
    }
    // LLAMA_TP_TRACE=1: one line per exchange op built - the two ranks must build the same sequence of row counts
    static const bool trace = getenv("LLAMA_TP_TRACE") && atoi(getenv("LLAMA_TP_TRACE")) != 0;
    if (trace) {
        fprintf(stderr, "tp trace: rank %d builds an exchange of %lld rows (%s)\n", g_tp_rank, (long long) ggml_nrows(cur),
                cur->name);
    }
    return ggml_tp_add_peer(ctx, cur, g_tp_rank);
}

extern "C" void llama_tp_check(void) {
    char msg[256];
    if (!ggml_backend_cuda_tp_check(msg, sizeof(msg))) {
        GGML_ABORT("%s", msg);
    }
}

static std::string g_tp_model_path;
extern "C" void llama_tp_set_model_path(const char * path) { g_tp_model_path = path ? path : ""; }

extern "C" unsigned llama_tp_seq(int rank) { return ggml_backend_cuda_tp_seq(rank, 0); }
extern "C" const char * llama_tp_model_path(void) {
    if (g_tp_model_path.empty()) {
        const char * env = getenv("LLAMA_TP_MODEL");
        if (env) {
            g_tp_model_path = env;
        }
    }
    return g_tp_model_path.c_str();
}

static const llama_model_tensor_buft_override * g_tp_overrides = nullptr;
extern "C" void llama_tp_set_buft_overrides(const llama_model_tensor_buft_override * o) { g_tp_overrides = o; }
static ggml_backend_buffer_type_t g_tp_cpu_buft = nullptr;
static llama_model_tensor_buft_override g_tp_def_overrides[] = {
    { "blk\\.[0-9]+\\.ffn_exps_packed",            nullptr },
    { "blk\\.[0-9]+\\.ffn_gate_exps\\.weight",     nullptr },
    { "blk\\.[0-9]+\\.ffn_up_exps\\.weight",       nullptr },
    { "blk\\.[0-9]+\\.ffn_gate_up_exps\\.weight",  nullptr },
    { "blk\\.[0-9]+\\.ffn_down_exps\\.weight",     nullptr },
    { "output\\.weight",                           nullptr },
    { nullptr, nullptr },
};
static std::vector<llama_model_tensor_buft_override> g_tp_merged_overrides;
extern "C" const llama_model_tensor_buft_override * llama_tp_buft_overrides(void) {
    if (!g_tp_cpu_buft) {
        g_tp_cpu_buft = ggml_backend_cpu_buffer_type();
    }
    const bool vsplit = llama_tp_vocab_split_on();
    if (g_tp_overrides) {
        g_tp_merged_overrides.clear();
        bool has_output = false;
        bool has_exps   = false;
        for (const auto * p = g_tp_overrides; p && p->pattern; ++p) {
            if (vsplit && strstr(p->pattern, "output") != nullptr) {
                continue;
            }
            g_tp_merged_overrides.push_back(*p);
            if (strstr(p->pattern, "output") != nullptr) {
                has_output = true;
            }
            if (strstr(p->pattern, "_exps") != nullptr && p->buft == g_tp_cpu_buft) {
                has_exps = true;
            }
        }
        // rank 1 points its routed experts at rank 0's host copies (post_load): they must be host tensors here too, also
        // when rank 0's list has no expert pattern (fit left none, e.g. while the last engine's VRAM was still being
        // released: rank 1 then tried to put all 53 GB of experts on its GPU and the load failed)
        if (!has_exps) {
            for (const auto & o : g_tp_def_overrides) {
                if (o.pattern && strstr(o.pattern, "_exps") != nullptr) {
                    g_tp_merged_overrides.push_back({ o.pattern, g_tp_cpu_buft });
                }
            }
        }
        if (!has_output && !vsplit) {
            g_tp_merged_overrides.push_back({ "output\\.weight", g_tp_cpu_buft });
        }
        g_tp_merged_overrides.push_back({ nullptr, nullptr });
        return g_tp_merged_overrides.data();
    }
    if (getenv("LLAMA_TP")) {
        g_tp_merged_overrides.clear();
        for (const auto & o : g_tp_def_overrides) {
            if (o.pattern) {
                if (vsplit && strstr(o.pattern, "output") != nullptr) {
                    continue;
                }
                g_tp_merged_overrides.push_back({ o.pattern, g_tp_cpu_buft });
            }
        }
        g_tp_merged_overrides.push_back({ nullptr, nullptr });
        return g_tp_merged_overrides.data();
    }
    return nullptr;
}

extern "C" bool llama_tp_draft_on(void) {
    static const bool on = getenv("LLAMA_TP") && atoi(getenv("LLAMA_TP")) != 0 &&
                           getenv("LLAMA_TP_DRAFT") && atoi(getenv("LLAMA_TP_DRAFT")) != 0;
    return on;
}

static std::string g_tp_draft_model_path;
extern "C" void llama_tp_set_draft_model_path(const char * path) { g_tp_draft_model_path = path ? path : ""; }
extern "C" const char * llama_tp_draft_model_path(void) { return g_tp_draft_model_path.c_str(); }

static const llama_model_tensor_buft_override * g_tp_draft_overrides = nullptr;
static std::vector<llama_model_tensor_buft_override> g_tp_draft_merged_overrides;
extern "C" void llama_tp_set_draft_buft_overrides(const llama_model_tensor_buft_override * o) { g_tp_draft_overrides = o; }
extern "C" const llama_model_tensor_buft_override * llama_tp_draft_buft_overrides(void) {
    if (!g_tp_cpu_buft) {
        g_tp_cpu_buft = ggml_backend_cpu_buffer_type();
    }
    const bool vsplit = llama_tp_vocab_split_on();
    g_tp_draft_merged_overrides.clear();
    bool has_output = false;
    bool has_exps   = false;
    for (const auto * p = g_tp_draft_overrides; p && p->pattern; ++p) {
        if (vsplit && strstr(p->pattern, "output") != nullptr) {
            continue;
        }
        g_tp_draft_merged_overrides.push_back(*p);
        if (strstr(p->pattern, "output") != nullptr) {
            has_output = true;
        }
        if (strstr(p->pattern, "_exps") != nullptr && p->buft == g_tp_cpu_buft) {
            has_exps = true;
        }
    }
    if (!has_exps) {
        for (const auto & o : g_tp_def_overrides) {
            if (o.pattern && strstr(o.pattern, "_exps") != nullptr) {
                g_tp_draft_merged_overrides.push_back({ o.pattern, g_tp_cpu_buft });
            }
        }
    }
    if (!has_output && !vsplit) {
        g_tp_draft_merged_overrides.push_back({ "output\\.weight", g_tp_cpu_buft });
    }
    g_tp_draft_merged_overrides.push_back({ nullptr, nullptr });
    return g_tp_draft_merged_overrides.data();
}

extern "C" void llama_tp_slots_reset(void) {
    ggml_backend_cuda_tp_reset();
}
