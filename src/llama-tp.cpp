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

// v-head blocks owned by this rank, in units of `per_head` elements per v-head
// (S for row/column blocks of state-sized data, 1 for per-head scalars)
// each group carries one q/k head and V/K v-heads; a rank owns a contiguous block of
// groups, so the v-head ranges it needs are contiguous as well
std::vector<Range> v_head_ranges(const Geometry & g, int64_t per_head) {
    const int64_t G   = g.V / g.K;        // v-heads per group
    const int64_t own = g.K / g.nr;       // groups owned by this rank
    return { { g.rank * own * G * per_head, own * G * per_head } };
}

std::vector<Range> qkv_rows(const Geometry & g) {
    const int64_t own = g.K / g.nr;
    const int64_t kb = g.rank * own;
    std::vector<Range> r;
    r.push_back({ kb * g.S, own * g.S });                       // q rows
    r.push_back({ g.K * g.S + kb * g.S, own * g.S });           // k rows
    const auto v = v_head_ranges(g, g.S);                       // v rows (contiguous)
    r.push_back({ 2 * g.K * g.S + v[0].begin, v[0].count });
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
ggml_backend_buffer_t alloc_private(const ggml_tensor * t, size_t bytes) {
    ggml_backend_buffer_type_t buft = t->buffer ? ggml_backend_buffer_get_type(t->buffer) : nullptr;
    if (buft == nullptr || ggml_backend_buft_is_host(buft)) {
        // lazy tensors have no buffer yet; give the slice a real one on the compute device
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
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
                llama_model_loader & ml, const std::vector<Range> & ranges, std::string & err) {
    const int64_t rb = row_bytes_of(t);
    const int64_t total = total_count(ranges);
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
    ggml_backend_buffer_t nb = alloc_private(t, dst_bytes);
    if (!nb) {
        err = "tp: alloc failed for " + name;
        return;
    }
    detach_into(t, nb, dst.data(), dst_bytes);
    t->ne[1] = total;
    fix_nb(t);
}

void apply_cols(const std::string & name, ggml_tensor * t, const llama_model_loader::llama_tensor_weight & w,
                llama_model_loader & ml, const std::vector<Range> & ranges, std::string & err) {
    const int64_t rb_full = row_bytes_of(t);
    const int64_t ne1 = t->ne[1];
    const int64_t total = total_count(ranges);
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
    fprintf(stderr, "Tpc: gather %s dst %ld\n", name.c_str(), (long) dst_bytes);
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
    fprintf(stderr, "Tpc: alloc %s\n", name.c_str());
    ggml_backend_buffer_t nb = alloc_private(t, dst_bytes);
    if (!nb) {
        err = "tp: alloc failed for " + name;
        return;
    }
    fprintf(stderr, "Tpc: detach %s\n", name.c_str());
    detach_into(t, nb, dst.data(), dst_bytes);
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

    const uint32_t nl = hp.n_layer();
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
    if (getenv("LLAMA_TP_NO_SLICE")) { return true; }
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

        if (mode == ROWS) {
            apply_rows(name, t, w, ml, ranges, err);
        } else {
            apply_cols(name, t, w, ml, ranges, err);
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

// ---- T3: exchange slots ----
static void * g_slots_ptr = nullptr;
static size_t g_slots_bytes = 0;
static ggml_backend_buffer_t g_slots_buf  = nullptr;
static const int TP_NMAX = 1024;

static void tp_slots_init(int64_t n_embd) {
    if (g_slots_buf) {
        GGML_ASSERT(g_slots_bytes == (size_t) 4 * TP_NMAX * (n_embd + 1) * sizeof(float));
        return;
    }
    g_slots_bytes = (size_t) 4 * TP_NMAX * (n_embd + 1) * sizeof(float);
    // pinned host memory via the GPU's host buffer type: the scheduler hands the UVA pointer
    // straight to kernels (coherent both ways) instead of uploading a private device copy
    // the CUDA/HIP backend exports its host buffer type directly: pinned coherent memory
    // that the scheduler passes straight to kernels under UVA (no device copy)
    ggml_backend_buffer_type_t host_buft = ggml_backend_cuda_host_buffer_type();
    if (!host_buft) {
        GGML_ABORT("tp: no GPU host buffer type");
    }
    g_slots_buf = ggml_backend_buft_alloc_buffer(host_buft, g_slots_bytes);
    if (!g_slots_buf) {
        GGML_ABORT("tp: cuda host buffer alloc failed");
    }
    g_slots_ptr = ggml_backend_buffer_get_base(g_slots_buf);
    memset(g_slots_ptr, 0, g_slots_bytes);
}

ggml_tensor * llama_tp_wrap(struct ggml_context * ctx, struct ggml_tensor * cur, int64_t n_tokens) {
    static int nw = 0;
    if (nw < 100000) {
        ++nw;
        fprintf(stderr, "TPWRAP rank=%d nr=%d ntok=%ld cur=[%ld,%ld]\n", g_tp_rank, g_tp_nranks,
                (long) n_tokens, (long) cur->ne[0], (long) cur->ne[1]); fflush(stderr);
    }
    if (g_tp_rank < 0 || g_tp_nranks != 2) {
        return cur;
    }
    static const int64_t tp_max = getenv("LLAMA_TP_MAX_EXCHANGE") ? atoi(getenv("LLAMA_TP_MAX_EXCHANGE")) : 16;
    if (n_tokens > tp_max || n_tokens > TP_NMAX) {
        return cur;
    }
    static const bool no_sum = getenv("LLAMA_TP_NO_SUM") != nullptr;
    if (no_sum) {
        return cur;
    }
    tp_slots_init(cur->ne[0]);

    struct ggml_tensor * slots = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cur->ne[0] + 1, 4 * TP_NMAX);
    if (ggml_backend_tensor_alloc(g_slots_buf, slots, g_slots_ptr) != GGML_STATUS_SUCCESS) {
        GGML_ABORT("tp: slots tensor alloc failed");
    }

    static int np = 0;
    if (np < 6) { ++np; fprintf(stderr, "TPPTR t=%p g=%p bytes=%zu\n", (void *) slots->data, g_slots_ptr, g_slots_bytes); fflush(stderr); }
    struct ggml_tensor * r = ggml_tp_add_peer(ctx, cur, slots);
    r->op_params[0] = g_tp_rank;
    return r;
}

static std::string g_tp_model_path;
extern "C" void llama_tp_set_model_path(const char * path) { g_tp_model_path = path ? path : ""; }

extern "C" void * llama_tp_slots_ptr(void) { return g_slots_ptr; }
extern "C" long llama_tp_slots_stride(void) { return (long) (g_slots_bytes / (sizeof(float) * 4 * TP_NMAX)); }
extern "C" long llama_tp_slots_nmax(void) { return (long) TP_NMAX; }

extern "C" float llama_tp_slots_seq(int rank) {
    if (!g_slots_ptr) {
        return -1.0f;
    }
    long st = (long) (g_slots_bytes / (sizeof(float) * 4 * TP_NMAX));
    return ((volatile float *) g_slots_ptr)[((long) rank * TP_NMAX + 0) * st];
}

extern "C" float llama_tp_slots_payload(int rank, int parity) {
    if (!g_slots_ptr) {
        return -1.0f;
    }
    long st = (long) (g_slots_bytes / (sizeof(float) * 4 * TP_NMAX));
    return ((volatile float *) g_slots_ptr)[(((long) rank * 2 + parity) * TP_NMAX + 0) * st + 1];
}

extern "C" long long llama_tp_slots_nonzero(void) {
    volatile float * sl = (volatile float *) g_slots_ptr;
    long long n = 0;
    long total = (long) (g_slots_bytes / sizeof(float));
    for (long i = 0; i < total; ++i) {
        if (sl[i] != 0.0f) {
            ++n;
        }
    }
    return n;
}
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
    { "blk\.[0-9]+\.ffn_gate_exps\.weight",  nullptr },
    { "blk\.[0-9]+\.ffn_up_exps\.weight",    nullptr },
    { "blk\.[0-9]+\.ffn_down_exps\.weight",  nullptr },
    { nullptr, nullptr },
};
extern "C" const llama_model_tensor_buft_override * llama_tp_buft_overrides(void) {
    if (g_tp_overrides) {
        return g_tp_overrides;
    }
    if (getenv("LLAMA_TP") && g_tp_cpu_buft == nullptr) {
        g_tp_cpu_buft = ggml_backend_cpu_buffer_type();
        for (auto & o : g_tp_def_overrides) {
            if (o.pattern) {
                o.buft = g_tp_cpu_buft;
            }
        }
        g_tp_overrides = g_tp_def_overrides;
    }
    return g_tp_overrides;
}

extern "C" void llama_tp_slots_reset(void) {
    if (g_slots_ptr) {
        memset(g_slots_ptr, 0, g_slots_bytes);
    }
}
