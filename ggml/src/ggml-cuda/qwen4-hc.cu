// Fused hyper-connection boundary for small batches (qwen4exp decoding).
//
// Between two blocks the graph runs, per token, 15 nodes on a [n_embd, hc] residual:
//   combine: SCALE, SIGMOID, SCALE, DSV4_HC_POST       residual += block * (2*sigmoid(inject/hc))
//   norm:    RMS_NORM, MUL                             xn = rms_norm(stream) * gamma
//   mix:     MUL_MAT inject, MUL_MAT down, SCALE, SILU  inject = W_i xn, lo = silu(W_d xn / hc)
//            MUL_MAT up, DSV4_HC_PRE                   mixed = mean_c xn_c * sigmoid(W_u lo)_c
// For one token these tensors are a few KiB: every node is a kernel launch and a pass over
// data that fits in cache, while only the three low-rank weights are real memory traffic.
// Three kernels do the same work:
//   K1 combine + grouped norm   (reads the residual once, writes the new residual and xn)
//   K2 W_i and W_d over xn      (one pass; xn in f16, written by K1 when the two follow each other)
//   K3 W_u with the gated stream mean as its epilogue (the four rows of an embedding
//      channel, e + c*n_embd, are computed by the same warp)
// The weights are Q8_0 (our quantization) or BF16 (as some quantizations publish them, e.g. ISTA's): a "block" is 32
// weights of a row either way; BF16 weights are exact in f32 and are multiplied there.

#include "qwen4-hc.cuh"
#include "common.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"

#include <cmath>

static constexpr int QWEN4_HC_MAX_TOKENS = 8;

// GGML_CUDA_QWEN4_HC_DP4A: 0 = original F16/F32 path, 1 = DP4A K2 + K3 (default), 2 = DP4A K2 only
static int qwen4_hc_dp4a_mode() {
    static const int m = [] {
        const char * e = getenv("GGML_CUDA_QWEN4_HC_DP4A");
        return e ? atoi(e) : 1;
    }();
    return m;
}

static bool qwen4_hc_weight_type(ggml_type t) {
    return t == GGML_TYPE_Q8_0 || t == GGML_TYPE_BF16;
}

// bytes of a row of n weights
template <ggml_type WT>
static __host__ __device__ __forceinline__ size_t qwen4_hc_row_bytes(int n) {
    return WT == GGML_TYPE_Q8_0 ? (size_t) (n / QK8_0) * sizeof(block_q8_0) : (size_t) n * sizeof(uint16_t);
}

// a BF16 pair (one 32-bit word, element order) as f32
static __device__ __forceinline__ float qwen4_hc_bf16_lo(const int w) { return __uint_as_float((unsigned) w << 16); }
static __device__ __forceinline__ float qwen4_hc_bf16_hi(const int w) { return __uint_as_float((unsigned) w & 0xffff0000u); }

static bool qwen4_hc_is_unary(const ggml_tensor * t, ggml_unary_op op) {
    return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op;
}

static bool qwen4_hc_f32_cont(const ggml_tensor * t) {
    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

// Collects the nodes of an expected op sequence starting at node i, allowing view-like nodes
// (no computation) in between. Fills idx[] with the positions of the expected ops, all[] and ops[]
// with every node of the span; views are reported separately so they can be declared as outputs.
struct qwen4_hc_span {
    int idx[8];
    int n_idx = 0;
    int all[24];
    ggml_op ops[24];
    int n_all = 0;
    int views[16];
    int n_views = 0;
};

static bool qwen4_hc_is_view(const ggml_tensor * t) {
    return t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW;
}

static bool qwen4_hc_collect(const ggml_cgraph * cgraph, int i, const ggml_op * expected, int n_expected,
        qwen4_hc_span & span) {
    int j = i;
    for (int k = 0; k < n_expected; ++k) {
        while (k > 0 && j < cgraph->n_nodes && qwen4_hc_is_view(cgraph->nodes[j]) && expected[k] != cgraph->nodes[j]->op) {
            if (span.n_all >= 24 || span.n_views >= 16) {
                return false;
            }
            span.views[span.n_views++] = j;
            span.ops[span.n_all] = cgraph->nodes[j]->op;
            span.all[span.n_all++] = j;
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != expected[k] || span.n_all >= 24) {
            return false;
        }
        span.idx[span.n_idx++] = j;
        span.ops[span.n_all] = cgraph->nodes[j]->op;
        span.all[span.n_all++] = j;
        ++j;
    }
    return true;
}

// the span is fusable if nothing outside uses an elided node; outputs are the given expected-op
// positions plus every view (views write nothing but may be read later)
static bool qwen4_hc_span_fusable(const ggml_cgraph * cgraph, const qwen4_hc_span & span,
        const int * out_k, int n_out_k) {
    int outputs[24];
    int n = 0;
    for (int k = 0; k < n_out_k; ++k) {
        outputs[n++] = span.idx[out_k[k]];
    }
    for (int k = 0; k < span.n_views; ++k) {
        outputs[n++] = span.views[k];
    }
    return ggml_can_fuse_subgraph_ext(cgraph, span.all, span.n_all, span.ops, outputs, n);
}

static bool qwen4_hc_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * al = (const char *) a->data, * ah = al + ggml_nbytes(a);
    const char * bl = (const char *) b->data, * bh = bl + ggml_nbytes(b);
    return al < bh && bl < ah;
}

static const ggml_tensor * qwen4_hc_view_base(const ggml_tensor * t) {
    while (t && qwen4_hc_is_view(t)) {
        t = t->src[0];
    }
    return t;
}

// ---------------------------------------------------------------- K1

// One workgroup per (stream, token): the norm is over the embedding of one stream. Every input of
// the stream (residual, block output, inject) is read before the barrier of the norm reduction and
// every output is written after it, so an output may alias the residual exactly (ggml-alloc gives
// the new residual, or xn, the old residual's memory); any other overlap refuses the fusion, since
// the block output and the inject are shared by the streams of a token.
static constexpr int QWEN4_HC_K1_THREADS = 1024;
static constexpr int QWEN4_HC_K1_PER_THREAD = 4; // n_embd <= 4096, 4 contiguous values per thread

// The block output is either read (block) or computed here (red.experts): the weighted reduction of the routed
// experts plus the gated shared expert, the arithmetic of moe_weighted_reduction_f32 in the same order (same bits),
// redone by each stream of a token.
struct qwen4_hc_reduction {
    const float * experts = nullptr;       // rows (token, expert) x n_embd
    const float * expert_scale = nullptr;  // per row, or nullptr
    const float * weights = nullptr;       // per row, or nullptr: 1 (ggml_mul_mat_id_sum's down: one row, already weighted)
    const float * sh = nullptr;            // shared expert, token x n_embd, or nullptr
    const float * sh_logit = nullptr;      // its gate's logit, per token
    int n_used = 0;
};

static constexpr int QWEN4_HC_RED_MAX_EXPERTS = 16;

// 4 contiguous values per thread, read and written 16 bytes at a time (n_embd % 4 == 0, 16-byte aligned rows): with
// the reduction computed here, one workgroup per (stream, token) reads ~11 rows of the embedding, and scalar loads
// made the fused kernel 6.6 us against 3.3 + 2.4 for K1 and the reduction (issue-bound on one CU).
static __device__ __forceinline__ float4 qwen4_hc_ld4(const float * p) { return *(const float4 *) p; }

// every load issued before the sum, then the arithmetic of moe_weighted_reduction_f32 in its order (same bits)
static __device__ __forceinline__ float4 qwen4_hc_block_value(const qwen4_hc_reduction & red, int t, int e, int n_embd) {
    const uint64_t first_row = (uint64_t) t * red.n_used;
    float4 v[QWEN4_HC_RED_MAX_EXPERTS];
#pragma unroll
    for (int expert = 0; expert < QWEN4_HC_RED_MAX_EXPERTS; ++expert) {
        v[expert] = expert < red.n_used ? qwen4_hc_ld4(red.experts + (first_row + expert) * n_embd + e) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    const float4 sh = red.sh != nullptr ? qwen4_hc_ld4(red.sh + (size_t) t * n_embd + e) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float s0 = red.expert_scale != nullptr ? red.expert_scale[first_row] : 1.0f;
    const float w0 = red.weights != nullptr ? red.weights[first_row] : 1.0f;
    float4 sum = make_float4((v[0].x * s0) * w0, (v[0].y * s0) * w0, (v[0].z * s0) * w0, (v[0].w * s0) * w0);
#pragma unroll
    for (int expert = 1; expert < QWEN4_HC_RED_MAX_EXPERTS; ++expert) {
        if (expert < red.n_used) {
            const uint64_t row = first_row + expert;
            const float sc = red.expert_scale != nullptr ? red.expert_scale[row] : 1.0f;
            const float w = red.weights != nullptr ? red.weights[row] : 1.0f;
            sum.x += (v[expert].x * sc) * w;
            sum.y += (v[expert].y * sc) * w;
            sum.z += (v[expert].z * sc) * w;
            sum.w += (v[expert].w * sc) * w;
        }
    }
    if (red.sh != nullptr) {
        const float g = 1.0f + expf(-red.sh_logit[t]);
        sum.x += sh.x / g;
        sum.y += sh.y / g;
        sum.z += sh.z / g;
        sum.w += sh.w / g;
    }
    return sum;
}

struct qwen4_hc_k1_args {
    const float * residual;
    const float * block;
    qwen4_hc_reduction red;
    const float * inject;
    const float * gamma;
    float * res_out;
    float * xn;
    half * xh;
    block_q8_1 * xq8;
    int n_embd, hc;
    float s1, b1, s2, b2, eps;
};

// the workgroup of stream c, token t (QWEN4_HC_K1_THREADS threads)
static __device__ __forceinline__ void qwen4_hc_combine_norm_body(const qwen4_hc_k1_args & a, const int c, const int t) {
    const float * residual = a.residual;
    const float * block = a.block;
    const qwen4_hc_reduction & red = a.red;
    const float * inject = a.inject;
    const float * gamma = a.gamma;
    float * res_out = a.res_out;
    float * xn = a.xn;
    half * xh = a.xh;
    const int n_embd = a.n_embd, hc = a.hc;
    const float s1 = a.s1, b1 = a.b1, s2 = a.s2, b2 = a.b2, eps = a.eps;

    const float v = inject[c + t*hc] * s1 + b1;
    const float w = (1.0f / (1.0f + expf(-v))) * s2 + b2;

    const size_t row = ((size_t) t*hc + c)*n_embd;
    const int e = 4*threadIdx.x;
    const bool active = e < n_embd;

    float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        const float4 bv = block ? qwen4_hc_ld4(block + (size_t) t*n_embd + e) : qwen4_hc_block_value(red, t, e, n_embd);
        const float4 ri = qwen4_hc_ld4(residual + row + e);
        r = make_float4(ri.x + bv.x * w, ri.y + bv.y * w, ri.z + bv.z * w, ri.w + bv.w * w);
    }
    float ss = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;

    __shared__ float partial[QWEN4_HC_K1_THREADS / 32];
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    ss = warp_reduce_sum(ss);
    if (lane == 0) {
        partial[warp] = ss;
    }
    __syncthreads(); // every input of the stream has been read
    float sum = lane < (int) (blockDim.x / WARP_SIZE) ? partial[lane] : 0.0f;
    sum = warp_reduce_sum(sum);
    const float scale = rsqrtf(sum / n_embd + eps);

    if (active) {
        const float4 g = qwen4_hc_ld4(gamma + (size_t) c*n_embd + e);
        const float4 xv = make_float4(r.x * scale * g.x, r.y * scale * g.y, r.z * scale * g.z, r.w * scale * g.w);
        *(float4 *) (res_out + row + e) = r;
        *(float4 *) (xn + row + e) = xv;
        if (xh) {
            // for K2, the same layout as xn
            half2 * h = (half2 *) (xh + row + e);
            h[0] = __floats2half2_rn(xv.x, xv.y);
            h[1] = __floats2half2_rn(xv.z, xv.w);
        }
        if (a.xq8) {
            const float amax4 = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
            const float amax  = warp_reduce_max<8>(amax4);
            const float d     = amax / 127.0f;
            const float inv_d = amax == 0.0f ? 0.0f : 127.0f / amax;
            const int8_t q0 = (int8_t) (amax == 0.0f ? 0 : __float2int_rn(xv.x * inv_d));
            const int8_t q1 = (int8_t) (amax == 0.0f ? 0 : __float2int_rn(xv.y * inv_d));
            const int8_t q2 = (int8_t) (amax == 0.0f ? 0 : __float2int_rn(xv.z * inv_d));
            const int8_t q3 = (int8_t) (amax == 0.0f ? 0 : __float2int_rn(xv.w * inv_d));
            const int qpack = ((int) (uint8_t) q0) | (((int) (uint8_t) q1) << 8) | (((int) (uint8_t) q2) << 16) | (((int) (uint8_t) q3) << 24);
            const int blk_in_row = (int) threadIdx.x >> 3;
            const int sub        = (int) threadIdx.x & 7;
            const size_t blk_idx = ((size_t) t * hc + c) * (size_t) (n_embd / QK8_1) + blk_in_row;
            ((int *) a.xq8[blk_idx].qs)[sub] = qpack;
            if (sub == 0) {
                a.xq8[blk_idx].ds = make_half2(__float2half(d), __float2half(0.0f));
            }
        }
    }
}

// launched with QWEN4_HC_K1_THREADS threads: the bound keeps NVIDIA's compiler at 64 registers (96 without it, a
// launch that fails "too many resources requested")
static __global__ void __launch_bounds__(QWEN4_HC_K1_THREADS, 1) qwen4_hc_combine_norm_f32(const qwen4_hc_k1_args a) {
    qwen4_hc_combine_norm_body(a, blockIdx.x, blockIdx.y);
}

static bool qwen4_hc_match_k1(const ggml_cgraph * cgraph, int i) {
    static const ggml_op ops[] = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST,
                                   GGML_OP_RMS_NORM, GGML_OP_MUL };
    const int outputs[] = { i + 3, i + 5 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 6, ops, outputs, 2)) {
        return false;
    }
    const ggml_tensor * sc1  = cgraph->nodes[i];
    const ggml_tensor * sig  = cgraph->nodes[i + 1];
    const ggml_tensor * sc2  = cgraph->nodes[i + 2];
    const ggml_tensor * post = cgraph->nodes[i + 3];
    const ggml_tensor * rms  = cgraph->nodes[i + 4];
    const ggml_tensor * mul  = cgraph->nodes[i + 5];

    const ggml_tensor * inject   = sc1->src[0];
    const ggml_tensor * block    = post->src[0];
    const ggml_tensor * residual = post->src[1];
    const ggml_tensor * gamma    = mul->src[1];

    const int64_t n_embd = residual->ne[0];
    const int64_t hc     = residual->ne[1];
    const int64_t T      = residual->ne[2];

    return qwen4_hc_is_unary(sig, GGML_UNARY_OP_SIGMOID) &&
        sig->src[0] == sc1 && sc2->src[0] == sig && post->src[2] == sc2 && post->src[3] == nullptr &&
        rms->src[0] == post && mul->src[0] == rms &&
        qwen4_hc_f32_cont(inject) && qwen4_hc_f32_cont(block) && qwen4_hc_f32_cont(residual) &&
        qwen4_hc_f32_cont(gamma) && qwen4_hc_f32_cont(post) && qwen4_hc_f32_cont(mul) &&
        residual->ne[3] == 1 && T >= 1 && T <= QWEN4_HC_MAX_TOKENS &&
        hc <= 4 && n_embd <= QWEN4_HC_K1_THREADS*QWEN4_HC_K1_PER_THREAD &&
        inject->ne[0] == hc && ggml_nelements(inject) == hc*T &&
        block->ne[0] == n_embd && ggml_nelements(block) == n_embd*T &&
        gamma->ne[0] == n_embd && gamma->ne[1] == hc && ggml_nelements(gamma) == n_embd*hc &&
        ggml_are_same_shape(post, residual) && ggml_are_same_shape(mul, residual);
}

// ---------------------------------------------------------------- K2

// xn is multiplied in f16 (the graph allows converting it down to F16, ggml_prec_set_src): the Q8_0 weights
// convert exactly, the products of two f16 are exact in f32 and are summed in f32. The activation is 10240
// per token and every row's workgroup reads it all, so its size matters: f16 halves the f32 traffic, and the
// conversion is free when K1 writes it (otherwise one launch, like the q8 quantization it replaces).
// Against an f64 reference (tests/hcbench, random data) the NMSE is ~3e-8, against 2 - 6e-5 for q8_1.
static __global__ void qwen4_hc_to_f16(const float * x, half * xh, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        xh[i] = __float2half(x[i]);
    }
}

// c + a.x*b.x + a.y*b.y with f32 accumulation
static __device__ __forceinline__ float qwen4_hc_dot2(const half2 a, const half2 b, const float c) {
#if defined(GGML_USE_HIP) && (defined(RDNA2) || defined(RDNA3) || defined(RDNA4) || defined(CDNA))
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    h2 av, bv;
    memcpy(&av, &a, 4);
    memcpy(&bv, &b, 4);
    return __builtin_amdgcn_fdot2(av, bv, c, false);
#else
    const float2 af = __half22float2(a);
    const float2 bf = __half22float2(b);
    return fmaf(af.y, bf.y, fmaf(af.x, bf.x, c));
#endif
}

static constexpr int QWEN4_HC_K2_WARPS = 4; // warps sharing one output row

static __global__ void qwen4_hc_to_q8_1(const float * x, block_q8_1 * xq8, int n_blocks) {
    const int ib = blockIdx.x;
    if (ib >= n_blocks) {
        return;
    }
    const int lane = threadIdx.x;
    const float v = x[(size_t) ib * QK8_1 + lane];
    const float amax = warp_reduce_max<QK8_1>(fabsf(v));
    const float d = amax / 127.0f;
    const float inv_d = amax == 0.0f ? 0.0f : 127.0f / amax;
    xq8[ib].qs[lane] = (int8_t) (amax == 0.0f ? 0 : __float2int_rn(v * inv_d));
    if (lane == 0) {
        xq8[ib].ds = make_half2(__float2half(d), __float2half(0.0f));
    }
}

struct qwen4_hc_k2_args {
    const void * wa;
    const void * wb;
    const half * xh;
    const block_q8_1 * xq8;
    float * out_a;
    float * out_b;
    int n_in, n_a, n_b;
    float s, b;
};

// the workgroup of an output row (QWEN4_HC_K2_WARPS warps, tid its thread), partial its shared memory
// (a row past the last, active false: the group only takes part in the block's barrier)
template <int T, ggml_type WT>
static __device__ __forceinline__ void qwen4_hc_down_inject_body(const qwen4_hc_k2_args & a, const int row, const int tid,
        float (*partial)[T], const bool active = true) {
    const int nb   = a.n_in / QK8_0;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const size_t rb = qwen4_hc_row_bytes<WT>(a.n_in);
    const char * wrow = row < a.n_a ? (const char *) a.wa + (size_t) row * rb : (const char *) a.wb + (size_t) (row - a.n_a) * rb;

    float acc[T] = { 0.0f };
    if constexpr (WT == GGML_TYPE_BF16) {
        // the 32 weights of a block (four 16-byte loads) times the f16 activations, in f32
        for (int ib = tid; active && ib < nb; ib += QWEN4_HC_K2_WARPS*WARP_SIZE) {
            const int4 * wb4 = (const int4 *) (wrow + (size_t) ib*QK8_0*sizeof(uint16_t));
            int wi[QK8_0/2];
#pragma unroll
            for (int q = 0; q < QK8_0/8; ++q) {
                const int4 v = wb4[q];
                wi[4*q + 0] = v.x; wi[4*q + 1] = v.y; wi[4*q + 2] = v.z; wi[4*q + 3] = v.w;
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int4 * xb = (const int4 *) (a.xh + (size_t) t*a.n_in + ib*QK8_0);
                float sum = 0.0f;
#pragma unroll
                for (int q = 0; q < QK8_0/8; ++q) {
                    const int4 v = xb[q];
                    const int vv[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        half2 xv;
                        memcpy(&xv, &vv[u], 4);
                        const float2 xf = __half22float2(xv);
                        sum = fmaf(qwen4_hc_bf16_lo(wi[4*q + u]), xf.x, sum);
                        sum = fmaf(qwen4_hc_bf16_hi(wi[4*q + u]), xf.y, sum);
                    }
                }
                acc[t] += sum;
            }
        }
    }
    const block_q8_0 * w = (const block_q8_0 *) wrow;
    for (int ib = tid; WT == GGML_TYPE_Q8_0 && active && ib < nb; ib += QWEN4_HC_K2_WARPS*WARP_SIZE) {
        const float dw = __half2float(w[ib].d);
        half2 wh[QK8_0/2];
#pragma unroll
        for (int j = 0; j < QK8_0/4; ++j) {
            const int wi = get_int_b2(w[ib].qs, j);
            wh[2*j + 0] = make_half2(__int2half_rn((int8_t) wi),         __int2half_rn((int8_t) (wi >> 8)));
            wh[2*j + 1] = make_half2(__int2half_rn((int8_t) (wi >> 16)), __int2half_rn((int8_t) (wi >> 24)));
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int4 * xb = (const int4 *) (a.xh + (size_t) t*a.n_in + ib*QK8_0);
            float sum = 0.0f;
#pragma unroll
            for (int q = 0; q < QK8_0/8; ++q) {
                const int4 v = xb[q];
                const int vv[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    half2 xv;
                    memcpy(&xv, &vv[u], 4);
                    sum = qwen4_hc_dot2(wh[4*q + u], xv, sum);
                }
            }
            acc[t] += dw * sum;
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            partial[warp][t] = v;
        }
    }
    __syncthreads();
    if (active && tid < T) {
        const int t = tid;
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < QWEN4_HC_K2_WARPS; ++k) {
            v += partial[k][t];
        }
        if (row < a.n_a) {
            a.out_a[(size_t) t*a.n_a + row] = v;
        } else {
            const float y = v * a.s + a.b;
            a.out_b[(size_t) t*a.n_b + row - a.n_a] = y / (1.0f + expf(-y));
        }
    }
}

// one workgroup per output row: rows [0, n_a) from W_a, [n_a, n_a + n_b) from W_b (then scale + silu);
// a thread takes whole Q8_0 blocks, neighbouring threads neighbouring blocks. With n_b = 0 it is a plain
// product (ggml_cuda_mul_mat_q8_0_f16, the unfused path), with the same numbers.
template <int T, ggml_type WT>
static __global__ void qwen4_hc_down_inject_f16(
        const void * wa, const void * wb, const half * xh,
        float * out_a, float * out_b, int n_in, int n_a, int n_b, float s, float b) {
    __shared__ float partial[QWEN4_HC_K2_WARPS][T];
    qwen4_hc_down_inject_body<T, WT>({ wa, wb, xh, nullptr, out_a, out_b, n_in, n_a, n_b, s, b }, blockIdx.x, threadIdx.x, partial);
}

// Coalesced Q8_0 x Q8_1 DP4A K2 body: 4 warps/row (128 threads/row = 8 rows per 1024-thread block in K1+K2, 41 blocks <= 73 < 84 CUs)
static constexpr int QWEN4_HC_K2_DP4A_WARPS = 4;
static constexpr int QWEN4_HC_K12_DP4A_ROWS = QWEN4_HC_K1_THREADS / (QWEN4_HC_K2_DP4A_WARPS * WARP_SIZE);

template <int T>
static __device__ __forceinline__ void qwen4_hc_down_inject_dp4a_body(const qwen4_hc_k2_args & a, const int row, const int tid,
        float (*partial)[T], const bool active = true) {
    const int nb   = a.n_in / QK8_0;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int grp  = tid >> 3;
    const int sub  = tid & 7;
    constexpr int N_GRPS = QWEN4_HC_K2_DP4A_WARPS * (WARP_SIZE / 8);
    const size_t rb = (size_t) nb * sizeof(block_q8_0);
    const char * wrow = row < a.n_a ? (const char *) a.wa + (size_t) row * rb : (const char *) a.wb + (size_t) (row - a.n_a) * rb;
    const block_q8_0 * w = (const block_q8_0 *) wrow;

    float acc[T] = { 0.0f };
    for (int ib = grp; active && ib < nb; ib += N_GRPS) {
        const float dw = __half2float(w[ib].d);
        const int   wi = get_int_b2(w[ib].qs, sub);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1 & xb = a.xq8[(size_t) t * nb + ib];
            const int xi = ((const int *) xb.qs)[sub];
            const float dx = __low2float(xb.ds);
            acc[t] = fmaf(dw * dx, (float) ggml_cuda_dp4a(wi, xi, 0), acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            partial[warp][t] = v;
        }
    }
    __syncthreads();
    if (active && tid < T) {
        const int t = tid;
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < QWEN4_HC_K2_DP4A_WARPS; ++k) {
            v += partial[k][t];
        }
        if (row < a.n_a) {
            a.out_a[(size_t) t * a.n_a + row] = v;
        } else {
            const float y = v * a.s + a.b;
            a.out_b[(size_t) t * a.n_b + row - a.n_a] = y / (1.0f + expf(-y));
        }
    }
}

template <int T>
static __global__ void qwen4_hc_down_inject_dp4a(
        const void * wa, const void * wb, const block_q8_1 * xq8,
        float * out_a, float * out_b, int n_in, int n_a, int n_b, float s, float b) {
    __shared__ float partial[QWEN4_HC_K2_DP4A_WARPS][T];
    qwen4_hc_down_inject_dp4a_body<T>({ wa, wb, nullptr, xq8, out_a, out_b, n_in, n_a, n_b, s, b }, blockIdx.x, threadIdx.x, partial);
}

// ---------------------------------------------------------------- K2 v2 (plan 2P.5, GGML_CUDA_QWEN4_HC_V2)
// The DP4A K2 above reads the whole activation (T x n_in as q8_1, 57.6 KB at T = 5) once per output row: 324 rows,
// ~18.7 MB of L1/L2 traffic for 3.5 MB of weights (12.6 us a call with K1, ~280 GB/s). Here a workgroup takes
// QWEN4_HC_K2V2_ROWS rows and one of QWEN4_HC_K2V2_SPLIT slices of n_in: the slice's weights (rows of 34-byte blocks,
// 16-byte aligned slices) and activations are copied into shared memory with 16-byte loads, all of them in flight at
// once, and the rows share the activations. Each row is then reduced as in the kernel above (four warps, eight lanes a
// block, the same products), the slices' sums go to a scratch buffer and the last workgroup of a row group adds them
// and applies the epilogue (a counter, reset by that workgroup).
static constexpr int QWEN4_HC_K2V2_ROWS    = 8;
static constexpr int QWEN4_HC_K2V2_THREADS = QWEN4_HC_K2V2_ROWS * QWEN4_HC_K2_DP4A_WARPS * WARP_SIZE;   // 1024
static constexpr int QWEN4_HC_K2V2_MAX_RG  = 128;   // row groups (1024 rows)
static constexpr int QWEN4_HC_K2V2_MAX_S   = 8;

static __device__ float    g_qwen4_hc_k2v2_part[QWEN4_HC_K2V2_MAX_S * QWEN4_HC_K2V2_MAX_RG * QWEN4_HC_K2V2_ROWS * QWEN4_HC_MAX_TOKENS];
static __device__ unsigned g_qwen4_hc_k2v2_cnt[QWEN4_HC_K2V2_MAX_RG];

static int qwen4_hc_v2_mode() {
    static const int m = [] {
        const char * e = getenv("GGML_CUDA_QWEN4_HC_V2");
        return e ? atoi(e) : 1;
    }();
    return m;
}
static int qwen4_hc_k2v2_split() {
    static const int s = [] {
        const char * e = getenv("GGML_CUDA_QWEN4_HC_K2_SPLIT");
        const int v = e ? atoi(e) : 4;
        return v >= 1 && v <= QWEN4_HC_K2V2_MAX_S ? v : 4;
    }();
    return s;
}

// copy n16 16-byte words (both pointers 16-byte aligned) with the block's threads
static __device__ __forceinline__ void qwen4_hc_copy16(void * dst, const void * src, int n16) {
    const int4 * s = (const int4 *) src;
    int4 * d = (int4 *) dst;
    for (int i = threadIdx.x; i < n16; i += blockDim.x) {
        d[i] = s[i];
    }
}

static __device__ __forceinline__ float qwen4_hc_load_f32_agent(const float * p) {
#if defined(GGML_USE_HIP)
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *(const volatile float *) p;
#endif
}

// wait_cnt/wait_n: when set (K1 in the same kernel), wait for *wait_cnt >= wait_n after staging the weights and before
// reading the activations
template <int T>
static __device__ __forceinline__ void qwen4_hc_k2v2_body(
        const void * wa, const void * wb, const block_q8_1 * xq8,
        float * out_a, float * out_b, int n_in, int n_a, int n_b, float s, float b, int n_split, int blk,
        char * smem, const unsigned * wait_cnt, unsigned wait_n) {
    const int nb   = n_in / QK8_0;              // blocks of a row
    const int nbs  = nb / n_split;              // blocks of a slice
    const int rg   = blk / n_split;             // row group
    const int sl   = blk % n_split;             // slice
    const int row0 = rg * QWEN4_HC_K2V2_ROWS;
    const int n_rows = n_a + n_b;
    const int nr   = min(QWEN4_HC_K2V2_ROWS, n_rows - row0);
    const int sw_bytes = nbs * (int) sizeof(block_q8_0);   // a row's slice
    char * s_w = smem;                                                  // [rows][sw_bytes]
    block_q8_1 * s_x = (block_q8_1 *) (s_w + QWEN4_HC_K2V2_ROWS * sw_bytes);   // [T][nbs]
    __shared__ float partial[QWEN4_HC_K2V2_ROWS][QWEN4_HC_K2_DP4A_WARPS][T];
    __shared__ bool last;

    const size_t rb = (size_t) nb * sizeof(block_q8_0);
    for (int r = 0; r < nr; ++r) {
        const int row = row0 + r;
        const char * src = row < n_a ? (const char *) wa + (size_t) row * rb : (const char *) wb + (size_t) (row - n_a) * rb;
        qwen4_hc_copy16(s_w + r * sw_bytes, src + (size_t) sl * sw_bytes, sw_bytes / 16);
    }
    if (wait_cnt) {
        if (threadIdx.x == 0) {
#if defined(GGML_USE_HIP)
            while (__hip_atomic_load(wait_cnt, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < wait_n) {
                ggml_cuda_poll_pause();
            }
#else
            while (ggml_cuda_load_relaxed_device(wait_cnt) < wait_n) {
                ggml_cuda_poll_pause();
            }
#endif
        }
        __syncthreads();
        ggml_cuda_fence_acquire_device();
    }
    for (int t = 0; t < T; ++t) {
        qwen4_hc_copy16(s_x + t * nbs, xq8 + (size_t) t * nb + (size_t) sl * nbs, nbs * (int) sizeof(block_q8_1) / 16);
    }
    __syncthreads();

    const int tid  = threadIdx.x;
    const int r    = tid / (QWEN4_HC_K2_DP4A_WARPS * WARP_SIZE);     // the row of this thread
    const int rt   = tid % (QWEN4_HC_K2_DP4A_WARPS * WARP_SIZE);
    const int lane = rt % WARP_SIZE;
    const int warp = rt / WARP_SIZE;
    const int grp  = rt >> 3;
    const int sub  = rt & 7;
    constexpr int N_GRPS = QWEN4_HC_K2_DP4A_WARPS * (WARP_SIZE / 8);
    float acc[T] = { 0.0f };
    if (r < nr) {
        const block_q8_0 * w = (const block_q8_0 *) (s_w + r * sw_bytes);
        for (int ib = grp; ib < nbs; ib += N_GRPS) {
            const float dw = __half2float(w[ib].d);
            const int   wi = get_int_b2(w[ib].qs, sub);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const block_q8_1 & xb = s_x[t * nbs + ib];
                const int xi = ((const int *) xb.qs)[sub];
                const float dx = __low2float(xb.ds);
                acc[t] = fmaf(dw * dx, (float) ggml_cuda_dp4a(wi, xi, 0), acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            partial[r][warp][t] = v;
        }
    }
    __syncthreads();
    if (tid < QWEN4_HC_K2V2_ROWS * T) {
        const int rr = tid / T, t = tid % T;
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < QWEN4_HC_K2_DP4A_WARPS; ++k) {
            v += partial[rr][k][t];
        }
        g_qwen4_hc_k2v2_part[((size_t) (sl * QWEN4_HC_K2V2_MAX_RG + rg) * QWEN4_HC_K2V2_ROWS + rr) * QWEN4_HC_MAX_TOKENS + t] = v;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
#if defined(GGML_USE_HIP)
        last = __hip_atomic_fetch_add(&g_qwen4_hc_k2v2_cnt[rg], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == (unsigned) n_split - 1;
#else
        last = atomicAdd(&g_qwen4_hc_k2v2_cnt[rg], 1u) == (unsigned) n_split - 1;
#endif
    }
    __syncthreads();
    if (!last) {
        return;
    }
    __threadfence();
    if (tid < nr * T) {
        const int rr = tid / T, t = tid % T;
        float v = 0.0f;
        for (int k = 0; k < n_split; ++k) {
            v += qwen4_hc_load_f32_agent(&g_qwen4_hc_k2v2_part[((size_t) (k * QWEN4_HC_K2V2_MAX_RG + rg) * QWEN4_HC_K2V2_ROWS + rr) * QWEN4_HC_MAX_TOKENS + t]);
        }
        const int row = row0 + rr;
        if (row < n_a) {
            out_a[(size_t) t * n_a + row] = v;
        } else {
            const float y = v * s + b;
            out_b[(size_t) t * n_b + row - n_a] = y / (1.0f + expf(-y));
        }
    }
    if (tid == 0) {
        g_qwen4_hc_k2v2_cnt[rg] = 0;   // for the next launch (stream-ordered)
    }
}

template <int T>
static __global__ void __launch_bounds__(QWEN4_HC_K2V2_THREADS, 1) qwen4_hc_down_inject_dp4a_v2(
        const void * wa, const void * wb, const block_q8_1 * xq8,
        float * out_a, float * out_b, int n_in, int n_a, int n_b, float s, float b, int n_split) {
    extern __shared__ __align__(16) char qwen4_hc_k2v2_smem[];
    qwen4_hc_k2v2_body<T>(wa, wb, xq8, out_a, out_b, n_in, n_a, n_b, s, b, n_split, blockIdx.x, qwen4_hc_k2v2_smem, nullptr, 0);
}

static size_t qwen4_hc_k2v2_smem_bytes(int n_in, int n_split, int T) {
    const int nbs = n_in / QK8_0 / n_split;
    return (size_t) QWEN4_HC_K2V2_ROWS * nbs * sizeof(block_q8_0) + (size_t) T * nbs * sizeof(block_q8_1);
}

// the v2 kernel can take this K2: slices of whole blocks, 16-byte aligned rows and slices, the scratch big enough
static bool qwen4_hc_k2v2_ok(const void * wa, const void * wb, const block_q8_1 * xq8, int n_in, int n_rows, int n_split) {
    const int nb = n_in / QK8_0;
    const auto al16 = [](const void * p) { return ((uintptr_t) p & 15) == 0; };
    return qwen4_hc_v2_mode() >= 1 && n_in % QK8_0 == 0 && nb % n_split == 0 &&
        ((nb / n_split) * sizeof(block_q8_0)) % 16 == 0 && (nb * sizeof(block_q8_0)) % 16 == 0 &&
        ((nb / n_split) * sizeof(block_q8_1)) % 16 == 0 && (nb * sizeof(block_q8_1)) % 16 == 0 &&
        al16(wa) && al16(wb) && al16(xq8) &&
        (n_rows + QWEN4_HC_K2V2_ROWS - 1) / QWEN4_HC_K2V2_ROWS <= QWEN4_HC_K2V2_MAX_RG &&
        qwen4_hc_k2v2_smem_bytes(n_in, n_split, QWEN4_HC_MAX_TOKENS) <= 60 * 1024;
}

template <int T>
static void qwen4_hc_down_inject_dp4a_v2_launch(
        const void * wa, const void * wb, const block_q8_1 * xq8,
        float * out_a, float * out_b, int n_in, int n_a, int n_b, int T_run, float s, float b, int n_split, cudaStream_t stream) {
    if constexpr (T > 1) {
        if (T_run < T) {
            qwen4_hc_down_inject_dp4a_v2_launch<T - 1>(wa, wb, xq8, out_a, out_b, n_in, n_a, n_b, T_run, s, b, n_split, stream);
            return;
        }
    }
    const size_t smem = qwen4_hc_k2v2_smem_bytes(n_in, n_split, T);
    const int n_rg = (n_a + n_b + QWEN4_HC_K2V2_ROWS - 1) / QWEN4_HC_K2V2_ROWS;
    qwen4_hc_down_inject_dp4a_v2<T><<<n_rg * n_split, QWEN4_HC_K2V2_THREADS, smem, stream>>>(
            wa, wb, xq8, out_a, out_b, n_in, n_a, n_b, s, b, n_split);
}

template <int T>
static void qwen4_hc_down_inject_dp4a_launch(
        const void * wa, const void * wb, const block_q8_1 * xq8,
        float * out_a, float * out_b, int n_in, int n_a, int n_b, int T_run, float s, float b, cudaStream_t stream) {
    if (T == QWEN4_HC_MAX_TOKENS) {   // the outer call: v2 when it applies
        const int n_split = qwen4_hc_k2v2_split();
        if (qwen4_hc_k2v2_ok(wa, wb, xq8, n_in, n_a + n_b, n_split)) {
            qwen4_hc_down_inject_dp4a_v2_launch<QWEN4_HC_MAX_TOKENS>(wa, wb, xq8, out_a, out_b, n_in, n_a, n_b, T_run, s, b, n_split, stream);
            return;
        }
    }
    if constexpr (T > 1) {
        if (T_run < T) {
            qwen4_hc_down_inject_dp4a_launch<T - 1>(wa, wb, xq8, out_a, out_b, n_in, n_a, n_b, T_run, s, b, stream);
            return;
        }
    }
    qwen4_hc_down_inject_dp4a<T><<<n_a + n_b, QWEN4_HC_K2_DP4A_WARPS * WARP_SIZE, 0, stream>>>(
            wa, wb, xq8, out_a, out_b, n_in, n_a, n_b, s, b);
}

template <int T, ggml_type WT>
static void qwen4_hc_down_inject_launch(
        const void * wa, const void * wb, const half * xh,
        float * out_a, float * out_b, int n_in, int n_a, int n_b, int T_run, float s, float b, cudaStream_t stream) {
    if constexpr (T > 1) {
        if (T_run < T) {
            qwen4_hc_down_inject_launch<T - 1, WT>(wa, wb, xh, out_a, out_b, n_in, n_a, n_b, T_run, s, b, stream);
            return;
        }
    }
    qwen4_hc_down_inject_f16<T, WT><<<n_a + n_b, QWEN4_HC_K2_WARPS*WARP_SIZE, 0, stream>>>(
            wa, wb, xh, out_a, out_b, n_in, n_a, n_b, s, b);
}

static void qwen4_hc_down_inject_launch(ggml_type wt,
        const void * wa, const void * wb, const half * xh,
        float * out_a, float * out_b, int n_in, int n_a, int n_b, int T_run, float s, float b, cudaStream_t stream) {
    if (wt == GGML_TYPE_BF16) {
        qwen4_hc_down_inject_launch<QWEN4_HC_MAX_TOKENS, GGML_TYPE_BF16>(wa, wb, xh, out_a, out_b, n_in, n_a, n_b, T_run, s, b, stream);
    } else {
        qwen4_hc_down_inject_launch<QWEN4_HC_MAX_TOKENS, GGML_TYPE_Q8_0>(wa, wb, xh, out_a, out_b, n_in, n_a, n_b, T_run, s, b, stream);
    }
}

// ---------------------------------------------------------------- K1 -> K2 in one kernel

// K1's workgroups first (hc*T of them, K1's own body and size), then workgroups of the same size, each running K2 for
// QWEN4_HC_K12_ROWS rows by groups of QWEN4_HC_K2_WARPS warps (K2's body: the same bits), after waiting for all of K1's (a
// counter). Only a K2 workgroup waits, only for workgroups of lower index, dispatched before it: no barrier, no residency
// condition (tests/hcbench/hcfuse.hip, also with another queue holding the device). K1 lasts a few us: the K2 workgroups
// do not stay resident long (after a long wait of many resident workgroups, the next kernel starts ~4 us later:
// tests/waitbench). The last workgroup to finish resets the counters.
static constexpr int QWEN4_HC_K12_ROWS = QWEN4_HC_K1_THREADS / (QWEN4_HC_K2_WARPS*WARP_SIZE);

static __device__ __attribute__((aligned(256))) unsigned g_qwen4_hc_k12[128];   // K1 done [0], finished [64]

template <int T, ggml_type WT>
__launch_bounds__(QWEN4_HC_K1_THREADS, 1)
static __global__ void qwen4_hc_k1_k2(const qwen4_hc_k1_args a1, const qwen4_hc_k2_args a2) {
    const int n_k1 = a1.hc * T;
    if ((int) blockIdx.x < n_k1) {
        qwen4_hc_combine_norm_body(a1, blockIdx.x % a1.hc, blockIdx.x / a1.hc);
        ggml_cuda_fence_release_device();
        __syncthreads();
        if (threadIdx.x == 0) {
            atomicAdd(&g_qwen4_hc_k12[0], 1u);
        }
    } else {
        if (threadIdx.x == 0) {
            while (ggml_cuda_load_relaxed_device(&g_qwen4_hc_k12[0]) < (unsigned) n_k1) {
                ggml_cuda_poll_pause();
            }
        }
        __syncthreads();
        ggml_cuda_fence_acquire_device();
        __shared__ float partial[QWEN4_HC_K12_ROWS][QWEN4_HC_K2_WARPS][T];
        const int g   = threadIdx.x / (QWEN4_HC_K2_WARPS*WARP_SIZE);
        const int row = ((int) blockIdx.x - n_k1) * QWEN4_HC_K12_ROWS + g;
        qwen4_hc_down_inject_body<T, WT>(a2, row, threadIdx.x % (QWEN4_HC_K2_WARPS*WARP_SIZE), partial[g], row < a2.n_a + a2.n_b);
    }
    if (threadIdx.x == 0 && atomicAdd(&g_qwen4_hc_k12[64], 1u) == gridDim.x - 1) {
        g_qwen4_hc_k12[0]  = 0;
        g_qwen4_hc_k12[64] = 0;
        __threadfence();
    }
}

template <int T>
__launch_bounds__(QWEN4_HC_K1_THREADS, 1)
static __global__ void qwen4_hc_k1_k2_dp4a(const qwen4_hc_k1_args a1, const qwen4_hc_k2_args a2) {
    const int n_k1 = a1.hc * T;
    if ((int) blockIdx.x < n_k1) {
        qwen4_hc_combine_norm_body(a1, blockIdx.x % a1.hc, blockIdx.x / a1.hc);
        ggml_cuda_fence_release_device();
        __syncthreads();
        if (threadIdx.x == 0) {
#if defined(GGML_USE_HIP)
            __hip_atomic_fetch_add(&g_qwen4_hc_k12[0], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
            atomicAdd(&g_qwen4_hc_k12[0], 1u);
#endif
        }
    } else {
        if (threadIdx.x == 0) {
#if defined(GGML_USE_HIP)
            while (__hip_atomic_load(&g_qwen4_hc_k12[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < (unsigned) n_k1) {
                ggml_cuda_poll_pause();
            }
#else
            while (ggml_cuda_load_relaxed_device(&g_qwen4_hc_k12[0]) < (unsigned) n_k1) {
                ggml_cuda_poll_pause();
            }
#endif
        }
        __syncthreads();
        ggml_cuda_fence_acquire_device();
        __shared__ float partial[QWEN4_HC_K12_DP4A_ROWS][QWEN4_HC_K2_DP4A_WARPS][T];
        const int g   = threadIdx.x / (QWEN4_HC_K2_DP4A_WARPS * WARP_SIZE);
        const int row = ((int) blockIdx.x - n_k1) * QWEN4_HC_K12_DP4A_ROWS + g;
        qwen4_hc_down_inject_dp4a_body<T>(a2, row, threadIdx.x % (QWEN4_HC_K2_DP4A_WARPS * WARP_SIZE), partial[g], row < a2.n_a + a2.n_b);
    }
#if defined(GGML_USE_HIP)
    if (threadIdx.x == 0 && __hip_atomic_fetch_add(&g_qwen4_hc_k12[64], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
        __hip_atomic_store(&g_qwen4_hc_k12[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&g_qwen4_hc_k12[64], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
#else
    if (threadIdx.x == 0 && atomicAdd(&g_qwen4_hc_k12[64], 1u) == gridDim.x - 1) {
        g_qwen4_hc_k12[0]  = 0;
        g_qwen4_hc_k12[64] = 0;
        __threadfence();
    }
#endif
}

// K1 then K2 v2 in one kernel: K1's workgroups first, then the K2 v2 workgroups, which stage their weights and only then
// wait for K1 (the same counter and reset as qwen4_hc_k1_k2_dp4a)
template <int T>
__launch_bounds__(QWEN4_HC_K1_THREADS, 1)
static __global__ void qwen4_hc_k1_k2v2(const qwen4_hc_k1_args a1, const qwen4_hc_k2_args a2, int n_split) {
    extern __shared__ __align__(16) char qwen4_hc_k12v2_smem[];
    const int n_k1 = a1.hc * T;
    if ((int) blockIdx.x < n_k1) {
        qwen4_hc_combine_norm_body(a1, blockIdx.x % a1.hc, blockIdx.x / a1.hc);
        ggml_cuda_fence_release_device();
        __syncthreads();
        if (threadIdx.x == 0) {
#if defined(GGML_USE_HIP)
            __hip_atomic_fetch_add(&g_qwen4_hc_k12[0], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
            atomicAdd(&g_qwen4_hc_k12[0], 1u);
#endif
        }
    } else {
        qwen4_hc_k2v2_body<T>(a2.wa, a2.wb, a2.xq8, a2.out_a, a2.out_b, a2.n_in, a2.n_a, a2.n_b, a2.s, a2.b, n_split,
                (int) blockIdx.x - n_k1, qwen4_hc_k12v2_smem, &g_qwen4_hc_k12[0], (unsigned) n_k1);
    }
#if defined(GGML_USE_HIP)
    if (threadIdx.x == 0 && __hip_atomic_fetch_add(&g_qwen4_hc_k12[64], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
        __hip_atomic_store(&g_qwen4_hc_k12[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&g_qwen4_hc_k12[64], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
#else
    if (threadIdx.x == 0 && atomicAdd(&g_qwen4_hc_k12[64], 1u) == gridDim.x - 1) {
        g_qwen4_hc_k12[0]  = 0;
        g_qwen4_hc_k12[64] = 0;
        __threadfence();
    }
#endif
}

template <int T>
static void qwen4_hc_k1_k2v2_launch(const qwen4_hc_k1_args & a1, const qwen4_hc_k2_args & a2, int T_run, int n_split, cudaStream_t stream) {
    if constexpr (T > 1) {
        if (T_run < T) {
            qwen4_hc_k1_k2v2_launch<T - 1>(a1, a2, T_run, n_split, stream);
            return;
        }
    }
    const int n_rg = (a2.n_a + a2.n_b + QWEN4_HC_K2V2_ROWS - 1) / QWEN4_HC_K2V2_ROWS;
    qwen4_hc_k1_k2v2<T><<<a1.hc * T + n_rg * n_split, QWEN4_HC_K1_THREADS, qwen4_hc_k2v2_smem_bytes(a2.n_in, n_split, T), stream>>>(
            a1, a2, n_split);
}

template <int T>
static void qwen4_hc_k1_k2_dp4a_launch(const qwen4_hc_k1_args & a1, const qwen4_hc_k2_args & a2, int T_run, cudaStream_t stream) {
    if (T == QWEN4_HC_MAX_TOKENS && qwen4_hc_v2_mode() >= 1) {   // the outer call: v2 when it applies
        const int n_split = qwen4_hc_k2v2_split();
        if (qwen4_hc_k2v2_ok(a2.wa, a2.wb, a2.xq8, a2.n_in, a2.n_a + a2.n_b, n_split)) {
            if (qwen4_hc_v2_mode() == 2) {   // K1 and K2 v2 as two launches
                qwen4_hc_combine_norm_f32<<<dim3(a1.hc, T_run), QWEN4_HC_K1_THREADS, 0, stream>>>(a1);
                qwen4_hc_down_inject_dp4a_v2_launch<QWEN4_HC_MAX_TOKENS>(a2.wa, a2.wb, a2.xq8, a2.out_a, a2.out_b, a2.n_in,
                        a2.n_a, a2.n_b, T_run, a2.s, a2.b, n_split, stream);
            } else {
                qwen4_hc_k1_k2v2_launch<QWEN4_HC_MAX_TOKENS>(a1, a2, T_run, n_split, stream);
            }
            return;
        }
    }
    if constexpr (T > 1) {
        if (T_run < T) {
            qwen4_hc_k1_k2_dp4a_launch<T - 1>(a1, a2, T_run, stream);
            return;
        }
    }
    const int k2_blocks = (a2.n_a + a2.n_b + QWEN4_HC_K12_DP4A_ROWS - 1) / QWEN4_HC_K12_DP4A_ROWS;
    if (a1.hc * T + k2_blocks > 76) {
        qwen4_hc_combine_norm_f32<<<dim3(a1.hc, T), QWEN4_HC_K1_THREADS, 0, stream>>>(a1);
        qwen4_hc_down_inject_dp4a<T><<<a2.n_a + a2.n_b, QWEN4_HC_K2_DP4A_WARPS * WARP_SIZE, 0, stream>>>(
            a2.wa, a2.wb, a2.xq8, a2.out_a, a2.out_b, a2.n_in, a2.n_a, a2.n_b, a2.s, a2.b);
    } else {
        qwen4_hc_k1_k2_dp4a<T><<<a1.hc * T + k2_blocks, QWEN4_HC_K1_THREADS, 0, stream>>>(a1, a2);
    }
}

template <int T, ggml_type WT>
static void qwen4_hc_k1_k2_launch(const qwen4_hc_k1_args & a1, const qwen4_hc_k2_args & a2, int T_run, cudaStream_t stream) {
    if constexpr (T > 1) {
        if (T_run < T) {
            qwen4_hc_k1_k2_launch<T - 1, WT>(a1, a2, T_run, stream);
            return;
        }
    }
    const int k2_blocks = (a2.n_a + a2.n_b + QWEN4_HC_K12_ROWS - 1) / QWEN4_HC_K12_ROWS;
    qwen4_hc_k1_k2<T, WT><<<a1.hc*T + k2_blocks, QWEN4_HC_K1_THREADS, 0, stream>>>(a1, a2);
}

static void qwen4_hc_to_f16_launch(const float * x, half * xh, int n, cudaStream_t stream) {
    qwen4_hc_to_f16<<<(n + 255) / 256, 256, 0, stream>>>(x, xh, n);
}

bool ggml_cuda_mul_mat_q8_0_f16_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    return qwen4_hc_weight_type(src0->type) && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src1->ne[1] >= 1 && src1->ne[1] <= QWEN4_HC_MAX_TOKENS && src0->ne[0] % QK8_0 == 0;
}

void ggml_cuda_mul_mat_q8_0_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_mul_mat_q8_0_f16_supported(src0, src1, dst));
    const int n = (int) src0->ne[0];
    const int T = (int) src1->ne[1];
    ggml_cuda_pool_alloc<half> xh(ctx.pool(), (size_t) T * n);
    qwen4_hc_to_f16_launch((const float *) src1->data, xh.get(), T * n, ctx.stream());
    qwen4_hc_down_inject_launch(src0->type, src0->data, nullptr, xh.get(),
            (float *) dst->data, nullptr, n, (int) src0->ne[1], 0, T, 1.0f, 0.0f, ctx.stream());
}

static bool qwen4_hc_match_k2(const ggml_cgraph * cgraph, int i, qwen4_hc_span & span) {
    static const ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY };
    const int out_k[] = { 0, 3 };
    if (!qwen4_hc_collect(cgraph, i, ops, 4, span) || !qwen4_hc_span_fusable(cgraph, span, out_k, 2)) {
        return false;
    }
    const ggml_tensor * mm_a = cgraph->nodes[span.idx[0]];
    const ggml_tensor * mm_b = cgraph->nodes[span.idx[1]];
    const ggml_tensor * sc   = cgraph->nodes[span.idx[2]];
    const ggml_tensor * silu = cgraph->nodes[span.idx[3]];
    const ggml_tensor * x    = mm_a->src[1];

    // the fused kernel multiplies xn in f16, as the unfused products do when the graph allows it
    return qwen4_hc_is_unary(silu, GGML_UNARY_OP_SILU) && silu->src[0] == sc && sc->src[0] == mm_b &&
        mm_b->src[1] == x &&
        (ggml_prec) ggml_get_op_params_i32(mm_a, 3) == GGML_PREC_F16 &&
        (ggml_prec) ggml_get_op_params_i32(mm_b, 3) == GGML_PREC_F16 &&
        qwen4_hc_weight_type(mm_a->src[0]->type) && mm_b->src[0]->type == mm_a->src[0]->type &&
        ggml_is_contiguous(mm_a->src[0]) && ggml_is_contiguous(mm_b->src[0]) &&
        ggml_nelements(mm_a->src[0]) == mm_a->src[0]->ne[0]*mm_a->src[0]->ne[1] &&
        ggml_nelements(mm_b->src[0]) == mm_b->src[0]->ne[0]*mm_b->src[0]->ne[1] &&
        qwen4_hc_f32_cont(x) && x->ne[2] == 1 && x->ne[3] == 1 &&
        x->ne[1] >= 1 && x->ne[1] <= QWEN4_HC_MAX_TOKENS && x->ne[0] % QK8_0 == 0 &&
        mm_a->src[0]->ne[0] == x->ne[0] && mm_b->src[0]->ne[0] == x->ne[0] &&
        qwen4_hc_f32_cont(mm_a) && qwen4_hc_f32_cont(silu);
}

// ---------------------------------------------------------------- K3

// one warp per embedding channel e: the rows e + c*n_embd of W_u (c < hc <= 4) go to four groups
// of 8 lanes (qwen4_hc_row_q8_0_f32); each group reduces its gate, then the gated mean over the streams
// is the epilogue
static constexpr int QWEN4_HC_K3_THREADS = 256;
static constexpr int QWEN4_HC_K3_MAX_LO  = 512;

// Q8_0 weights times f32 activations without quantizing them, for a row of nb blocks read by a group of
// 8 lanes: lane k takes the k-th int (4 weights) of every block and the group reduces. x is [T][nb*32] (shared
// memory). Used both by the fused up/pre kernel and by the unfused product whose src[1] may not be
// converted below F32 (ggml_prec_set_src, ggml_cuda_mul_mat_q8_0_f32): the two paths compute the same numbers.
// NB > 0: nb known at compile time, the loop unrolled whole (every weight load issued at once; with a bound known at
// run time the compiler waits for each pair of blocks). Faster for one token, slower for three (9.60 -> 10.36 us).
template <int T, int NB = 0, ggml_type WT = GGML_TYPE_Q8_0>
static __device__ __forceinline__ void qwen4_hc_row_q8_0_f32(
        const char * wrow, int nb_rt, const float * x, int k, float * acc) {
    const int nb = NB > 0 ? NB : nb_rt;
    const float4 * x4 = (const float4 *) x;   // lane k reads the k-th float4 of a block: no bank conflict
    const int n4 = nb*QK8_0/4;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }
    const block_q8_0 * wr = (const block_q8_0 *) wrow;
    const auto block = [&](const int ib) {
        if constexpr (WT == GGML_TYPE_BF16) {
            // the same four weights of the block as BF16 (8 bytes)
            const int2 wi = *(const int2 *) (wrow + ((size_t) ib*QK8_0 + 4*k)*sizeof(uint16_t));
            const float w0 = qwen4_hc_bf16_lo(wi.x), w1 = qwen4_hc_bf16_hi(wi.x);
            const float w2 = qwen4_hc_bf16_lo(wi.y), w3 = qwen4_hc_bf16_hi(wi.y);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 xv = x4[t*n4 + ib*(QK8_0/4) + k];
                acc[t] += w0*xv.x + w1*xv.y + w2*xv.z + w3*xv.w;
            }
            return;
        }
        const float dw = __half2float(wr[ib].d);
        const int   wi = get_int_b2(wr[ib].qs, k);
        const float w0 = (float) (int8_t) (wi      );
        const float w1 = (float) (int8_t) (wi >>  8);
        const float w2 = (float) (int8_t) (wi >> 16);
        const float w3 = (float) (int8_t) (wi >> 24);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xv = x4[t*n4 + ib*(QK8_0/4) + k];
            acc[t] += dw * (w0*xv.x + w1*xv.y + w2*xv.z + w3*xv.w);
        }
    };
    if constexpr (NB > 0) {
#pragma unroll
        for (int ib = 0; ib < NB; ++ib) {
            block(ib);
        }
    } else {
#pragma unroll 2
        for (int ib = 0; ib < nb; ++ib) {
            block(ib);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = warp_reduce_sum<8>(acc[t]);
    }
}

// x (n floats, contiguous) into shared memory, n <= MAX: every load is issued before the first store, so
// the copy costs one memory latency rather than one per round
template <int MAX>
static __device__ __forceinline__ void qwen4_hc_load_shared(const float * x, int n, float * xs) {
    constexpr int ROUNDS = (MAX + 255) / 256;   // workgroups of at least 256 threads
    float v[ROUNDS];
#pragma unroll
    for (int r = 0; r < ROUNDS; ++r) {
        const int i = threadIdx.x + r*blockDim.x;
        v[r] = i < n ? x[i] : 0.0f;
    }
#pragma unroll
    for (int r = 0; r < ROUNDS; ++r) {
        const int i = threadIdx.x + r*blockDim.x;
        if (i < n) {
            xs[i] = v[r];
        }
    }
}

struct qwen4_hc_k3_args {
    const void * w;
    const float * lo;
    const float * xn;
    float * mixed;
    int n_lo, n_embd, hc;
    float scale;
    block_q8_1 * mixed_q8_1;
};

// workgroup bx (blockDim.x threads), smem its shared memory
template <int T, int NB = 0, ggml_type WT = GGML_TYPE_Q8_0>
static __device__ __forceinline__ void qwen4_hc_up_pre_body(const qwen4_hc_k3_args & a, const int bx, float * smem) {
    const int n_lo = a.n_lo, n_embd = a.n_embd, hc = a.hc;
    const int nb = n_lo / QK8_0;
    qwen4_hc_load_shared<T*QWEN4_HC_K3_MAX_LO>(a.lo, T*n_lo, smem);
    __syncthreads();

    const int e = bx * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (e < n_embd) {
        const int c = lane >> 3;
        const int k = lane & 7;

        float acc[T];
        qwen4_hc_row_q8_0_f32<T, NB, WT>((const char *) a.w + ((size_t) (e + min(c, hc - 1)*n_embd)) * qwen4_hc_row_bytes<WT>(n_lo),
                nb, smem, k, acc);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float m = (c < hc && k == 0) ? a.xn[((size_t) t*hc + c) * n_embd + e] / (1.0f + expf(-acc[t])) : 0.0f;
            m += __shfl_xor_sync(0xffffffff, m, 8, WARP_SIZE);
            m += __shfl_xor_sync(0xffffffff, m, 16, WARP_SIZE);
            if (lane == 0) {
                a.mixed[(size_t) t*n_embd + e] = a.scale * m;
                if (a.mixed_q8_1) {
                    smem[T*n_lo + t*QK8_1 + threadIdx.x / WARP_SIZE] = a.scale * m;
                }
            }
        }
    }
    if (a.mixed_q8_1) {
        // warp t quantizes the QK8_1 outputs of token t, lane = index in the block (quantize_q8_1's layout)
        __syncthreads();
        const int wt = threadIdx.x / WARP_SIZE;
        if (wt < T) {
            const float v    = smem[T*n_lo + wt*QK8_1 + lane];
            const float amax = warp_reduce_max<QK8_1>(fabsf(v));
            const float sum  = warp_reduce_sum<QK8_1>(v);
            const float d    = amax / 127.0f;
            block_q8_1 & y = a.mixed_q8_1[((size_t) wt*n_embd + bx * QK8_1) / QK8_1];
            y.qs[lane] = amax == 0.0f ? 0 : roundf(v / d);
            if (lane == 0) {
                y.ds = make_half2(d, sum);
            }
        }
    }
}

// mixed_q8_1 (null: none): the q8_1 of mixed as quantize_q8_1 writes it, for the product that reads it; then a
// workgroup has QK8_1 warps (n_embd % QK8_1 == 0): its outputs are one q8_1 block per token. Up to 1024 threads: the
// bound keeps NVIDIA's compiler at 64 registers (66 - 67 at 7 - 8 tokens without it: the launch failed on an A4000)
template <int T, int NB = 0, ggml_type WT = GGML_TYPE_Q8_0>
static __global__ void __launch_bounds__(1024, 1) qwen4_hc_up_pre_q8_0(
        const void * w, const float * lo, const float * xn, float * mixed,
        int n_lo, int n_embd, int hc, float scale, block_q8_1 * mixed_q8_1) {
    extern __shared__ float qwen4_hc_k3_smem[];
    qwen4_hc_up_pre_body<T, NB, WT>({ w, lo, xn, mixed, n_lo, n_embd, hc, scale, mixed_q8_1 }, blockIdx.x, qwen4_hc_k3_smem);
}

template <int T>
static __global__ void __launch_bounds__(1024, 1) qwen4_hc_up_pre_dp4a(
        const void * w, const float * lo, const float * xn, float * mixed,
        int n_lo, int n_embd, int hc, float scale, block_q8_1 * mixed_q8_1) {
    extern __shared__ char qwen4_hc_k3_dp4a_smem[];
    const int nb = n_lo / QK8_1;
    const int lane = threadIdx.x % WARP_SIZE;
    const int w_id = threadIdx.x / WARP_SIZE;
    const int w_cnt = blockDim.x / WARP_SIZE;

    float * s_out = (float *) qwen4_hc_k3_dp4a_smem;
    block_q8_1 * s_lo = (block_q8_1 *) (s_out + (mixed_q8_1 ? (size_t) T * QK8_1 : 0));

    for (int b = w_id; b < T * nb; b += w_cnt) {
        const float v = lo[(size_t) b * QK8_1 + lane];
        const float amax = warp_reduce_max<QK8_1>(fabsf(v));
        const float d = amax / 127.0f;
        const float inv_d = amax == 0.0f ? 0.0f : 127.0f / amax;
        s_lo[b].qs[lane] = (int8_t) (amax == 0.0f ? 0 : __float2int_rn(v * inv_d));
        if (lane == 0) {
            s_lo[b].ds = make_half2(__float2half(d), __float2half(0.0f));
        }
    }
    __syncthreads();

    const int e = blockIdx.x * w_cnt + w_id;
    if (e < n_embd) {
        const int c = lane >> 3;
        const int k = lane & 7;
        const size_t rb = (size_t) nb * sizeof(block_q8_0);
        const block_q8_0 * wr = (const block_q8_0 *) ((const char *) w + ((size_t) (e + min(c, hc - 1) * n_embd)) * rb);

        float acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[t] = 0.0f;
        }
#pragma unroll 2
        for (int ib = 0; ib < nb; ++ib) {
            const float dw = __half2float(wr[ib].d);
            const int   wi = get_int_b2(wr[ib].qs, k);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const block_q8_1 & xb = s_lo[t * nb + ib];
                const int xi = ((const int *) xb.qs)[k];
                const float dx = __low2float(xb.ds);
                acc[t] = fmaf(dw * dx, (float) ggml_cuda_dp4a(wi, xi, 0), acc[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[t] = warp_reduce_sum<8>(acc[t]);
            float m = (c < hc && k == 0) ? xn[((size_t) t * hc + c) * n_embd + e] / (1.0f + expf(-acc[t])) : 0.0f;
            m += __shfl_xor_sync(0xffffffff, m, 8, WARP_SIZE);
            m += __shfl_xor_sync(0xffffffff, m, 16, WARP_SIZE);
            if (lane == 0) {
                const float val = scale * m;
                mixed[(size_t) t * n_embd + e] = val;
                if (mixed_q8_1) {
                    s_out[t * QK8_1 + w_id] = val;
                }
            }
        }
    }
    if (mixed_q8_1) {
        __syncthreads();
        if (w_id < T) {
            const float v    = s_out[w_id * QK8_1 + lane];
            const float amax = warp_reduce_max<QK8_1>(fabsf(v));
            const float sum  = warp_reduce_sum<QK8_1>(v);
            const float d    = amax / 127.0f;
            block_q8_1 & y = mixed_q8_1[((size_t) w_id * n_embd + blockIdx.x * QK8_1) / QK8_1];
            y.qs[lane] = amax == 0.0f ? 0 : roundf(v / d);
            if (lane == 0) {
                y.ds = make_half2(d, sum);
            }
        }
    }
}

// K3 v2 (plan 2P.5): QWEN4_HC_K3V2_E outputs per workgroup, a warp each as above. The workgroup's hc weight row ranges
// (contiguous, QWEN4_HC_K3V2_E rows of 34 * n_lo / 32 bytes each) are copied into shared memory with 16-byte loads first,
// all in flight while lo is quantized; the products then read shared memory only.
static constexpr int QWEN4_HC_K3V2_E = 32;

static size_t qwen4_hc_k3v2_smem_bytes(int n_lo, int hc, int T) {
    const int nb = n_lo / QK8_1;
    return (size_t) hc * QWEN4_HC_K3V2_E * nb * sizeof(block_q8_0) + (size_t) T * nb * sizeof(block_q8_1) +
        (size_t) T * QWEN4_HC_K3V2_E * sizeof(float);
}

static bool qwen4_hc_k3v2_ok(const void * w, int n_lo, int n_embd, int hc) {
    const size_t rb = (size_t) (n_lo / QK8_1) * sizeof(block_q8_0);
    return (qwen4_hc_v2_mode() == 1 || qwen4_hc_v2_mode() == 2) && n_lo % QK8_1 == 0 && n_embd % QWEN4_HC_K3V2_E == 0 &&
        hc >= 1 && hc <= 4 && ((uintptr_t) w & 15) == 0 && (QWEN4_HC_K3V2_E * rb) % 16 == 0 && ((size_t) n_embd * rb) % 16 == 0 &&
        ((size_t) hc * QWEN4_HC_K3V2_E * rb) % 16 == 0 && qwen4_hc_k3v2_smem_bytes(n_lo, hc, QWEN4_HC_MAX_TOKENS) <= 60 * 1024;
}

template <int T>
static __global__ void __launch_bounds__(QWEN4_HC_K3V2_E * WARP_SIZE, 1) qwen4_hc_up_pre_dp4a_v2(
        const void * w, const float * lo, const float * xn, float * mixed,
        int n_lo, int n_embd, int hc, float scale, block_q8_1 * mixed_q8_1) {
    extern __shared__ __align__(16) char qwen4_hc_k3v2_smem[];
    const int nb = n_lo / QK8_1;
    const int rb = nb * (int) sizeof(block_q8_0);
    const int lane = threadIdx.x % WARP_SIZE;
    const int w_id = threadIdx.x / WARP_SIZE;
    const int e0 = blockIdx.x * QWEN4_HC_K3V2_E;

    char * s_w = qwen4_hc_k3v2_smem;                                                  // [hc][E rows]
    block_q8_1 * s_lo = (block_q8_1 *) (s_w + (size_t) hc * QWEN4_HC_K3V2_E * rb);    // [T][nb]
    float * s_out = (float *) (s_lo + T * nb);                                        // [T][E]

    for (int c = 0; c < hc; ++c) {
        qwen4_hc_copy16(s_w + (size_t) c * QWEN4_HC_K3V2_E * rb,
                (const char *) w + ((size_t) c * n_embd + e0) * rb, QWEN4_HC_K3V2_E * rb / 16);
    }
    for (int b = w_id; b < T * nb; b += QWEN4_HC_K3V2_E) {
        const float v = lo[(size_t) b * QK8_1 + lane];
        const float amax = warp_reduce_max<QK8_1>(fabsf(v));
        const float d = amax / 127.0f;
        const float inv_d = amax == 0.0f ? 0.0f : 127.0f / amax;
        s_lo[b].qs[lane] = (int8_t) (amax == 0.0f ? 0 : __float2int_rn(v * inv_d));
        if (lane == 0) {
            s_lo[b].ds = make_half2(__float2half(d), __float2half(0.0f));
        }
    }
    __syncthreads();

    const int e = e0 + w_id;
    const int c = lane >> 3;
    const int k = lane & 7;
    const block_q8_0 * wr = (const block_q8_0 *) (s_w + ((size_t) min(c, hc - 1) * QWEN4_HC_K3V2_E + w_id) * rb);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }
#pragma unroll 2
    for (int ib = 0; ib < nb; ++ib) {
        const float dw = __half2float(wr[ib].d);
        const int   wi = get_int_b2(wr[ib].qs, k);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1 & xb = s_lo[t * nb + ib];
            const int xi = ((const int *) xb.qs)[k];
            const float dx = __low2float(xb.ds);
            acc[t] = fmaf(dw * dx, (float) ggml_cuda_dp4a(wi, xi, 0), acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = warp_reduce_sum<8>(acc[t]);
        float m = (c < hc && k == 0) ? xn[((size_t) t * hc + c) * n_embd + e] / (1.0f + expf(-acc[t])) : 0.0f;
        m += __shfl_xor_sync(0xffffffff, m, 8, WARP_SIZE);
        m += __shfl_xor_sync(0xffffffff, m, 16, WARP_SIZE);
        if (lane == 0) {
            const float val = scale * m;
            mixed[(size_t) t * n_embd + e] = val;
            s_out[t * QWEN4_HC_K3V2_E + w_id] = val;
        }
    }
    if (mixed_q8_1) {
        static_assert(QWEN4_HC_K3V2_E == QK8_1, "a workgroup quantizes one q8_1 block per token");
        __syncthreads();
        if (w_id < T) {
            const float v    = s_out[w_id * QK8_1 + lane];
            const float amax = warp_reduce_max<QK8_1>(fabsf(v));
            const float sum  = warp_reduce_sum<QK8_1>(v);
            const float d    = amax / 127.0f;
            block_q8_1 & y = mixed_q8_1[((size_t) w_id * n_embd + e0) / QK8_1];
            y.qs[lane] = amax == 0.0f ? 0 : roundf(v / d);
            if (lane == 0) {
                y.ds = make_half2(d, sum);
            }
        }
    }
}

template <int T>
static void qwen4_hc_up_pre_dp4a_v2_launch(cudaStream_t stream, const void * w, const float * lo, const float * xn, float * mixed,
        int n_lo, int n_embd, int hc, int T_run, float scale, block_q8_1 * mixed_q8_1) {
    if constexpr (T > 1) {
        if (T_run < T) {
            qwen4_hc_up_pre_dp4a_v2_launch<T - 1>(stream, w, lo, xn, mixed, n_lo, n_embd, hc, T_run, scale, mixed_q8_1);
            return;
        }
    }
    qwen4_hc_up_pre_dp4a_v2<T><<<n_embd / QWEN4_HC_K3V2_E, QWEN4_HC_K3V2_E * WARP_SIZE, qwen4_hc_k3v2_smem_bytes(n_lo, hc, T), stream>>>(
            w, lo, xn, mixed, n_lo, n_embd, hc, scale, mixed_q8_1);
}

template <int T>
static void qwen4_hc_up_pre_dp4a_launch(int grid, int block, size_t smem, cudaStream_t stream,
        const void * w, const float * lo, const float * xn, float * mixed,
        int n_lo, int n_embd, int hc, int T_run, float scale, block_q8_1 * mixed_q8_1) {
    if constexpr (T > 1) {
        if (T_run < T) {
            qwen4_hc_up_pre_dp4a_launch<T - 1>(grid, block, smem, stream, w, lo, xn, mixed, n_lo, n_embd, hc, T_run, scale, mixed_q8_1);
            return;
        }
    }
    qwen4_hc_up_pre_dp4a<T><<<grid, block, smem, stream>>>(w, lo, xn, mixed, n_lo, n_embd, hc, scale, mixed_q8_1);
}

static constexpr int QWEN4_HC_MM_MAX_N = 1024;

// dst[t][r] = W[r] . x[t] for Q8_0 or BF16 W [nrows][n <= QWEN4_HC_MM_MAX_N], f32 x [T][n]: four rows per warp
template <int T, ggml_type WT>
static __global__ void qwen4_hc_mul_mat_q8_0_f32(const void * w, const float * x, float * dst, int n, int nrows) {
    extern __shared__ float qwen4_hc_mm_smem[];
    qwen4_hc_load_shared<T*QWEN4_HC_MM_MAX_N>(x, T*n, qwen4_hc_mm_smem);
    __syncthreads();
    const int lane = threadIdx.x % WARP_SIZE;
    const int row  = (blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE) * 4 + (lane >> 3);
    if (row - (lane >> 3) >= nrows) {
        return;
    }
    const int nb = n / QK8_0;
    float acc[T];
    qwen4_hc_row_q8_0_f32<T, 0, WT>((const char *) w + (size_t) min(row, nrows - 1) * qwen4_hc_row_bytes<WT>(n), nb,
            qwen4_hc_mm_smem, lane & 7, acc);
    if (row < nrows && (lane & 7) == 0) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            dst[(size_t) t*nrows + row] = acc[t];
        }
    }
}

template <int T, ggml_type WT>
static void qwen4_hc_mul_mat_launch(const void * w, const float * x, float * dst, int n, int nrows, int T_run,
        cudaStream_t stream) {
    if constexpr (T > 1) {
        if (T_run < T) {
            qwen4_hc_mul_mat_launch<T - 1, WT>(w, x, dst, n, nrows, T_run, stream);
            return;
        }
    }
    const int warps = 8;
    qwen4_hc_mul_mat_q8_0_f32<T, WT><<<(nrows + 4*warps - 1) / (4*warps), warps*WARP_SIZE, (size_t) T*n*sizeof(float), stream>>>(
            w, x, dst, n, nrows);
}

bool ggml_cuda_mul_mat_q8_0_f32_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    return qwen4_hc_weight_type(src0->type) && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src1->ne[1] >= 1 && src1->ne[1] <= QWEN4_HC_MAX_TOKENS && src0->ne[0] % QK8_0 == 0 &&
        src0->ne[0] <= QWEN4_HC_MM_MAX_N;
}

void ggml_cuda_mul_mat_q8_0_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_mul_mat_q8_0_f32_supported(src0, src1, dst));
    if (src0->type == GGML_TYPE_BF16) {
        qwen4_hc_mul_mat_launch<QWEN4_HC_MAX_TOKENS, GGML_TYPE_BF16>(src0->data, (const float *) src1->data,
                (float *) dst->data, (int) src0->ne[0], (int) src0->ne[1], (int) src1->ne[1], ctx.stream());
    } else {
        qwen4_hc_mul_mat_launch<QWEN4_HC_MAX_TOKENS, GGML_TYPE_Q8_0>(src0->data, (const float *) src1->data,
                (float *) dst->data, (int) src0->ne[0], (int) src0->ne[1], (int) src1->ne[1], ctx.stream());
    }
}

template <int T, ggml_type WT>
static void qwen4_hc_up_pre_launch(int grid, int block, size_t smem, cudaStream_t stream,
        const void * w, const float * lo, const float * xn, float * mixed,
        int n_lo, int n_embd, int hc, int T_run, float scale, block_q8_1 * mixed_q8_1) {
    if constexpr (T > 1) {
        if (T_run < T) {
            qwen4_hc_up_pre_launch<T - 1, WT>(grid, block, smem, stream, w, lo, xn, mixed, n_lo, n_embd, hc, T_run, scale, mixed_q8_1);
            return;
        }
    }
    qwen4_hc_up_pre_q8_0<T, 0, WT><<<grid, block, smem, stream>>>(w, lo, xn, mixed, n_lo, n_embd, hc, scale, mixed_q8_1);
}

// one token: the kernel with nb = n_lo / QK8_0 known at compile time (NB down to 1), the generic one past the bound
template <int NB, ggml_type WT>
static void qwen4_hc_up_pre_launch_1(int grid, int block, size_t smem, cudaStream_t stream,
        const void * w, const float * lo, const float * xn, float * mixed,
        int n_lo, int n_embd, int hc, float scale, block_q8_1 * mixed_q8_1) {
    if constexpr (NB > 1) {
        if (n_lo / QK8_0 < NB) {
            qwen4_hc_up_pre_launch_1<NB - 1, WT>(grid, block, smem, stream, w, lo, xn, mixed, n_lo, n_embd, hc, scale, mixed_q8_1);
            return;
        }
    }
    if (n_lo / QK8_0 == NB) {
        qwen4_hc_up_pre_q8_0<1, NB, WT><<<grid, block, smem, stream>>>(w, lo, xn, mixed, n_lo, n_embd, hc, scale, mixed_q8_1);
    } else {
        qwen4_hc_up_pre_q8_0<1, 0, WT><<<grid, block, smem, stream>>>(w, lo, xn, mixed, n_lo, n_embd, hc, scale, mixed_q8_1);
    }
}

template <ggml_type WT>
static void qwen4_hc_up_pre_launch_t(int grid, int block, size_t smem, cudaStream_t stream,
        const void * w, const float * lo, const float * xn, float * mixed,
        int n_lo, int n_embd, int hc, int T, float scale, block_q8_1 * mixed_q8_1) {
    if (T == 1) {
        qwen4_hc_up_pre_launch_1<QWEN4_HC_K3_MAX_LO / QK8_0, WT>(grid, block, smem, stream, w, lo, xn, mixed, n_lo, n_embd, hc,
                scale, mixed_q8_1);
    } else {
        qwen4_hc_up_pre_launch<QWEN4_HC_MAX_TOKENS, WT>(grid, block, smem, stream, w, lo, xn, mixed, n_lo, n_embd, hc, T,
                scale, mixed_q8_1);
    }
}

static bool qwen4_hc_match_k3(const ggml_cgraph * cgraph, int i, qwen4_hc_span & span) {
    static const ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_DSV4_HC_PRE };
    const int out_k[] = { 1 };
    if (!qwen4_hc_collect(cgraph, i, ops, 2, span) || !qwen4_hc_span_fusable(cgraph, span, out_k, 1)) {
        return false;
    }
    const ggml_tensor * mm  = cgraph->nodes[span.idx[0]];
    const ggml_tensor * pre = cgraph->nodes[span.idx[1]];
    const ggml_tensor * lo  = mm->src[1];
    const ggml_tensor * xn  = pre->src[0];

    const int64_t n_embd = xn->ne[0];
    const int64_t hc     = xn->ne[1];
    const int64_t T      = xn->ne[2];

    // the fused kernel multiplies lo in f32, as the unfused product does when the graph forbids converting lo
    return qwen4_hc_view_base(pre->src[1]) == mm && ggml_is_contiguous(pre->src[1]) &&
        ggml_get_op_params_i32(pre, 1) != 0 && (ggml_prec) ggml_get_op_params_i32(mm, 3) == GGML_PREC_F32 &&
        qwen4_hc_weight_type(mm->src[0]->type) && ggml_is_contiguous(mm->src[0]) &&
        qwen4_hc_f32_cont(lo) && qwen4_hc_f32_cont(xn) && qwen4_hc_f32_cont(pre) && qwen4_hc_f32_cont(mm) &&
        hc >= 1 && hc <= 4 && T >= 1 && T <= QWEN4_HC_MAX_TOKENS && xn->ne[3] == 1 &&
        lo->ne[0] % QK8_0 == 0 && lo->ne[0] <= QWEN4_HC_K3_MAX_LO && ggml_nelements(lo) == lo->ne[0]*T &&
        mm->src[0]->ne[0] == lo->ne[0] && mm->src[0]->ne[1] == n_embd*hc &&
        ggml_nelements(pre) == n_embd*T;
}

// ---------------------------------------------------------------- entry

void ggml_cuda_qwen4_hc_alloc_deps(const ggml_cgraph * cgraph, void (*add)(void *, ggml_tensor *, ggml_tensor *), void * user) {
    for (int i = 0; i < cgraph->n_nodes; i++) {
        qwen4_hc_span span;
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && qwen4_hc_match_k3(cgraph, i, span)) {
            ggml_tensor * mm  = cgraph->nodes[span.idx[0]];
            ggml_tensor * pre = cgraph->nodes[span.idx[1]];
            add(user, mm->src[1], pre);   // lo alive until pre: the fused kernel reads it while writing pre
        }
    }
}

// views write nothing: only K2's two real outputs enter the overlap check
static bool qwen4_hc_k2_ranges_ok(const ggml_cgraph * cgraph, int i, const qwen4_hc_span & span,
        bool (*check_ranges)(const ggml_cgraph *, int, int, const int *, int)) {
    const int outputs[] = { span.idx[0], span.idx[3] };
    return check_ranges(cgraph, i, span.n_all, outputs, 2);
}

static void qwen4_hc_k2_launch(const ggml_cgraph * cgraph, const qwen4_hc_span & span, const half * xh, cudaStream_t stream) {
    ggml_tensor *       mm_a = cgraph->nodes[span.idx[0]];
    const ggml_tensor * mm_b = cgraph->nodes[span.idx[1]];
    const ggml_tensor * sc   = cgraph->nodes[span.idx[2]];
    ggml_tensor *       silu = cgraph->nodes[span.idx[3]];
    const ggml_tensor * x    = mm_a->src[1];
    qwen4_hc_down_inject_launch(mm_a->src[0]->type, mm_a->src[0]->data, mm_b->src[0]->data, xh,
            (float *) mm_a->data, (float *) silu->data, (int) x->ne[0], (int) mm_a->src[0]->ne[1], (int) mm_b->src[0]->ne[1],
            (int) x->ne[1], ggml_get_op_params_f32(sc, 0), ggml_get_op_params_f32(sc, 1), stream);
}

// K1 at nodes i .. i + 5 (and K2 right after it when it matches). red: the block output is computed by K1 from the
// weighted reduction that produces it (its tensors given in red_ins, checked like the other inputs), nullptr: read.
// A workgroup per (stream, token) reads all of its stream's inputs before writing its stream's outputs: an output may
// alias the residual exactly (same layout: ggml-alloc gives the new residual the previous one's memory), whatever the
// number of tokens. Any other overlap refuses the fusion (the block output and the inject have another per-token
// layout, gamma is shared). Returns the nodes to skip after i, 0 if refused.
static int qwen4_hc_fuse_k1(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i,
        bool (*check_ranges)(const ggml_cgraph *, int, int, const int *, int),
        const qwen4_hc_reduction * red, const ggml_tensor * const * red_ins = nullptr, int n_red_ins = 0) {
    cudaStream_t stream = ctx.stream();
    const ggml_tensor * post_n = cgraph->nodes[i + 3];
    const ggml_tensor * mul_n  = cgraph->nodes[i + 5];
    std::vector<const ggml_tensor *> ins = { cgraph->nodes[i]->src[0], mul_n->src[1] };
    if (red) {
        ins.insert(ins.end(), red_ins, red_ins + n_red_ins);
    } else {
        ins.push_back(post_n->src[0]);
    }
    const ggml_tensor * res    = post_n->src[1];
    const ggml_tensor * outs[2] = { post_n, mul_n };
    bool ok = !qwen4_hc_overlap(post_n, mul_n);
    for (const ggml_tensor * o : outs) {
        for (const ggml_tensor * in : ins) {
            ok = ok && (in == nullptr || !qwen4_hc_overlap(o, in));
        }
        ok = ok && (!qwen4_hc_overlap(o, res) ||
                    (o->data == res->data && ggml_nbytes(o) == ggml_nbytes(res) && ggml_is_contiguous(res) && ggml_is_contiguous(o)));
    }
    // 16-byte rows (qwen4_hc_ld4); the xh scratch comes from the pool, aligned
    const auto al16 = [](const void * p) { return ((uintptr_t) p & 15) == 0; };
    ok = ok && post_n->src[1]->ne[0] % 4 == 0 && al16(post_n->data) && al16(mul_n->data) && al16(post_n->src[1]->data) &&
         al16(mul_n->src[1]->data) && (red ? al16(red->experts) && (!red->sh || al16(red->sh)) : al16(post_n->src[0]->data));
    if (!ok) {
        return 0;
    }
    const ggml_tensor * sc1  = cgraph->nodes[i];
    const ggml_tensor * sc2  = cgraph->nodes[i + 2];
    ggml_tensor *       post = cgraph->nodes[i + 3];
    const ggml_tensor * rms  = cgraph->nodes[i + 4];
    ggml_tensor *       mul  = cgraph->nodes[i + 5];
    const ggml_tensor * residual = post->src[1];
    const int n_embd = (int) residual->ne[0];
    const int hc     = (int) residual->ne[1];
    const int T      = (int) residual->ne[2];
    float eps;
    memcpy(&eps, rms->op_params, sizeof(float));

    // K2 right after (views in between) on this xn: K1 also writes xn in f16 for it, no conversion launch
    int j = i + 6;
    while (j < cgraph->n_nodes && qwen4_hc_is_view(cgraph->nodes[j])) {
        ++j;
    }
    qwen4_hc_span span2;
    const bool with_k2 = j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_MUL_MAT &&
        qwen4_hc_match_k2(cgraph, j, span2) && qwen4_hc_view_base(cgraph->nodes[span2.idx[0]]->src[1]) == mul &&
        qwen4_hc_k2_ranges_ok(cgraph, j, span2, check_ranges);
    const bool k2_dp4a = with_k2 && qwen4_hc_dp4a_mode() >= 1 &&
        cgraph->nodes[span2.idx[0]]->src[0]->type == GGML_TYPE_Q8_0 && n_embd % QK8_1 == 0;
    ggml_cuda_pool_alloc<half> xh(ctx.pool());
    ggml_cuda_pool_alloc<block_q8_1> xq8(ctx.pool());
    if (with_k2) {
        if (k2_dp4a) {
            xq8.alloc((size_t) T * hc * (n_embd / QK8_1));
        } else {
            xh.alloc((size_t) T * hc * n_embd);
        }
    }
    const qwen4_hc_k1_args a1 = {
            (const float *) residual->data, red ? nullptr : (const float *) post->src[0]->data, red ? *red : qwen4_hc_reduction(),
            (const float *) sc1->src[0]->data, (const float *) mul->src[1]->data,
            (float *) post->data, (float *) mul->data, (with_k2 && !k2_dp4a) ? xh.get() : nullptr, k2_dp4a ? xq8.get() : nullptr,
            n_embd, hc,
            ggml_get_op_params_f32(sc1, 0), ggml_get_op_params_f32(sc1, 1),
            ggml_get_op_params_f32(sc2, 0), ggml_get_op_params_f32(sc2, 1), eps };
    if (with_k2) {   // K1 and K2 in one kernel
        ggml_tensor *       mm_a = cgraph->nodes[span2.idx[0]];
        const ggml_tensor * mm_b = cgraph->nodes[span2.idx[1]];
        const ggml_tensor * sc   = cgraph->nodes[span2.idx[2]];
        ggml_tensor *       silu = cgraph->nodes[span2.idx[3]];
        const ggml_tensor * x    = mm_a->src[1];
        const qwen4_hc_k2_args a2 = { mm_a->src[0]->data, mm_b->src[0]->data,
            k2_dp4a ? nullptr : xh.get(), k2_dp4a ? xq8.get() : nullptr,
            (float *) mm_a->data, (float *) silu->data, (int) x->ne[0], (int) mm_a->src[0]->ne[1],
            (int) mm_b->src[0]->ne[1], ggml_get_op_params_f32(sc, 0), ggml_get_op_params_f32(sc, 1) };
        if (k2_dp4a) {
            qwen4_hc_k1_k2_dp4a_launch<QWEN4_HC_MAX_TOKENS>(a1, a2, T, stream);
        } else if (mm_a->src[0]->type == GGML_TYPE_BF16) {
            qwen4_hc_k1_k2_launch<QWEN4_HC_MAX_TOKENS, GGML_TYPE_BF16>(a1, a2, T, stream);
        } else {
            qwen4_hc_k1_k2_launch<QWEN4_HC_MAX_TOKENS, GGML_TYPE_Q8_0>(a1, a2, T, stream);
        }
        CUDA_CHECK(cudaGetLastError());
        return (j - i) + span2.n_all - 1;
    }
    qwen4_hc_combine_norm_f32<<<dim3(hc, T), QWEN4_HC_K1_THREADS, 0, stream>>>(a1);
    return 5;
}

int ggml_cuda_try_fuse_qwen4_hc(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i,
        bool (*check_ranges)(const ggml_cgraph *, int, int, const int *, int)) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_QWEN4_HC") != nullptr; // A/B against the unfused ops
    if (disabled) {
        return 0;
    }
    const ggml_tensor * node = cgraph->nodes[i];
    cudaStream_t stream = ctx.stream();

    if (node->op == GGML_OP_SCALE && qwen4_hc_match_k1(cgraph, i)) {
        return qwen4_hc_fuse_k1(ctx, cgraph, i, check_ranges, nullptr);
    }

    qwen4_hc_span span2;
    if (node->op == GGML_OP_MUL_MAT && qwen4_hc_match_k2(cgraph, i, span2) && qwen4_hc_k2_ranges_ok(cgraph, i, span2, check_ranges)) {
        ggml_tensor *       mm_a = cgraph->nodes[span2.idx[0]];
        const ggml_tensor * mm_b = cgraph->nodes[span2.idx[1]];
        const ggml_tensor * sc   = cgraph->nodes[span2.idx[2]];
        ggml_tensor *       silu = cgraph->nodes[span2.idx[3]];
        const ggml_tensor * x    = mm_a->src[1];
        if (qwen4_hc_dp4a_mode() >= 1 && mm_a->src[0]->type == GGML_TYPE_Q8_0 && ((int) x->ne[0]) % QK8_1 == 0) {
            const int n_blk = (int) (ggml_nelements(x) / QK8_1);
            ggml_cuda_pool_alloc<block_q8_1> xq8(ctx.pool(), (size_t) n_blk);
            qwen4_hc_to_q8_1<<<n_blk, QK8_1, 0, stream>>>((const float *) x->data, xq8.get(), n_blk);
            qwen4_hc_down_inject_dp4a_launch<QWEN4_HC_MAX_TOKENS>(mm_a->src[0]->data, mm_b->src[0]->data, xq8.get(),
                    (float *) mm_a->data, (float *) silu->data, (int) x->ne[0], (int) mm_a->src[0]->ne[1],
                    (int) mm_b->src[0]->ne[1], (int) x->ne[1], ggml_get_op_params_f32(sc, 0), ggml_get_op_params_f32(sc, 1), stream);
        } else {
            ggml_cuda_pool_alloc<half> xh(ctx.pool(), (size_t) ggml_nelements(x));
            qwen4_hc_to_f16_launch((const float *) x->data, xh.get(), (int) ggml_nelements(x), stream);
            qwen4_hc_k2_launch(cgraph, span2, xh.get(), stream);
        }
        return span2.n_all - 1;
    }

    qwen4_hc_span span3;
    if (node->op == GGML_OP_MUL_MAT && qwen4_hc_match_k3(cgraph, i, span3)) {
        const ggml_tensor * mm  = cgraph->nodes[span3.idx[0]];
        ggml_tensor *       pre = cgraph->nodes[span3.idx[1]];
        const ggml_tensor * lo  = mm->src[1];
        const ggml_tensor * xn  = pre->src[0];
        // the kernel reads the weights, lo (every workgroup, into shared memory) and xn. ggml-alloc may
        // give the output the memory of lo, dead once the product read it: lo is then copied first (two
        // launches, against three unfused), so the fusion no longer depends on the placement. An
        // overlap with xn refuses it.
        if (qwen4_hc_overlap(pre, xn) || !ggml_is_contiguous(lo)) {
            return 0;
        }
        GGML_UNUSED(check_ranges);
        ggml_cuda_pool_alloc<float> lo_copy(ctx.pool());
        const float * lo_d = (const float *) lo->data;
        if (qwen4_hc_overlap(pre, lo)) {
            lo_copy.alloc(ggml_nelements(lo));
            CUDA_CHECK(cudaMemcpyAsync(lo_copy.get(), lo->data, ggml_nbytes(lo), cudaMemcpyDeviceToDevice, stream));
            lo_d = lo_copy.get();
        }
        const int n_lo   = (int) lo->ne[0];
        const int n_embd = (int) xn->ne[0];
        const int hc     = (int) xn->ne[1];
        const int T      = (int) xn->ne[2];
        // the q8_1 of the output too when the next quantized product reads it: QK8_1 warps per workgroup, the
        // outputs of a workgroup quantized together at the end
        block_q8_1 * q8_1 = n_embd % QK8_1 == 0 ? (block_q8_1 *) ggml_cuda_q8_1_produce(ctx, cgraph, span3.idx[1]) : nullptr;
        const int warps = q8_1 ? QK8_1 : QWEN4_HC_K3_THREADS / WARP_SIZE;
        const int grid = (n_embd + warps - 1) / warps;
        if (qwen4_hc_dp4a_mode() == 1 && mm->src[0]->type == GGML_TYPE_Q8_0 && qwen4_hc_k3v2_ok(mm->src[0]->data, n_lo, n_embd, hc)) {
            qwen4_hc_up_pre_dp4a_v2_launch<QWEN4_HC_MAX_TOKENS>(stream, mm->src[0]->data, lo_d, (const float *) xn->data,
                    (float *) pre->data, n_lo, n_embd, hc, T, ggml_get_op_params_f32(pre, 0), q8_1);
        } else if (qwen4_hc_dp4a_mode() == 1 && mm->src[0]->type == GGML_TYPE_Q8_0 && n_lo % QK8_1 == 0) {
            const size_t smem_dp4a = (size_t) T * ((q8_1 ? (size_t) QK8_1 * sizeof(float) : 0) + (size_t) (n_lo / QK8_1) * sizeof(block_q8_1));
            qwen4_hc_up_pre_dp4a_launch<QWEN4_HC_MAX_TOKENS>(grid, warps*WARP_SIZE, smem_dp4a, stream, mm->src[0]->data, lo_d,
                    (const float *) xn->data, (float *) pre->data, n_lo, n_embd, hc, T, ggml_get_op_params_f32(pre, 0), q8_1);
        } else if (mm->src[0]->type == GGML_TYPE_BF16) {
            const size_t smem = (size_t) T * (n_lo + (q8_1 ? QK8_1 : 0)) * sizeof(float);
            qwen4_hc_up_pre_launch_t<GGML_TYPE_BF16>(grid, warps*WARP_SIZE, smem, stream, mm->src[0]->data, lo_d,
                    (const float *) xn->data, (float *) pre->data, n_lo, n_embd, hc, T, ggml_get_op_params_f32(pre, 0), q8_1);
        } else {
            const size_t smem = (size_t) T * (n_lo + (q8_1 ? QK8_1 : 0)) * sizeof(float);
            qwen4_hc_up_pre_launch_t<GGML_TYPE_Q8_0>(grid, warps*WARP_SIZE, smem, stream, mm->src[0]->data, lo_d,
                    (const float *) xn->data, (float *) pre->data, n_lo, n_embd, hc, T, ggml_get_op_params_f32(pre, 0), q8_1);
        }
        return span3.n_all - 1;
    }

    return 0;
}

bool ggml_cuda_qwen4_hc_k1_at(const ggml_cgraph * cgraph, int i) {
    return i + 5 < cgraph->n_nodes && cgraph->nodes[i]->op == GGML_OP_SCALE && qwen4_hc_match_k1(cgraph, i);
}

int ggml_cuda_qwen4_hc_fuse_reduction_k1(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int start, int k1,
        bool (*check_ranges)(const ggml_cgraph *, int, int, const int *, int),
        const ggml_tensor * experts, const ggml_tensor * expert_scale, const ggml_tensor * weights,
        const ggml_tensor * sh, const ggml_tensor * sh_logit) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_QWEN4_HC") != nullptr || getenv("GGML_CUDA_DISABLE_REDUCE_K1") != nullptr;
    if (disabled || experts->ne[1] > QWEN4_HC_RED_MAX_EXPERTS || !ggml_cuda_qwen4_hc_k1_at(cgraph, k1) ||
            cgraph->nodes[k1 + 3]->src[0] != cgraph->nodes[k1 - 1]) {
        return 0;
    }
    const ggml_tensor * block = cgraph->nodes[k1 - 1];
    if (experts->ne[0] != block->ne[0] || experts->ne[2] * experts->ne[3] != cgraph->nodes[k1 + 3]->ne[2]) {
        return 0;
    }
    // the block output is used by K1 only: nothing but K1's two outputs leaves the span
    const int count = k1 + 6 - start;
    if (count > 32) {
        return 0;
    }
    enum ggml_op ops[32];
    for (int k = 0; k < count; k++) {
        ops[k] = cgraph->nodes[start + k]->op;
    }
    const int outputs[2] = { k1 + 3, k1 + 5 };
    if (!ggml_can_fuse_subgraph(cgraph, start, count, ops, outputs, 2)) {
        return 0;
    }
    qwen4_hc_reduction red;
    red.experts = (const float *) experts->data;
    red.expert_scale = expert_scale ? (const float *) expert_scale->data : nullptr;
    red.weights = weights ? (const float *) weights->data : nullptr;
    red.sh = sh ? (const float *) sh->data : nullptr;
    red.sh_logit = sh_logit ? (const float *) sh_logit->data : nullptr;
    red.n_used = (int) experts->ne[1];
    const ggml_tensor * red_ins[5] = { experts, expert_scale, weights, sh, sh_logit };
    const int skip = qwen4_hc_fuse_k1(ctx, cgraph, k1, check_ranges, &red, red_ins, 5);
    return skip > 0 ? (k1 - start) + skip : 0;
}
