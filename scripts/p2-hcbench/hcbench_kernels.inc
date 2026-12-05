// kernels of hcbench.hip: old (the production DP4A kernels) and candidates
#ifndef TT
#define TT 5
#endif
constexpr int T = TT;
constexpr int NCOPY = 48;
constexpr int N_EMBD = 2560, HC = 4, N_LO = 320, N_IN = N_EMBD * HC, N_A = 24, N_B = 300;
static int g_T;

static void * W3[NCOPY]; static void * W2A[NCOPY]; static void * W2B[NCOPY];
static float * d_lo, * d_xn, * d_mix[2], * d_oa[2], * d_ob[2];
static block_q8_1 * d_mq[2], * d_xq8;

// ------------------------------------------------------------------ K3 old
template <int T>
static __global__ void __launch_bounds__(1024, 1) k3_old(
        const void * w, const float * lo, const float * xn, float * mixed,
        int n_lo, int n_embd, int hc, float scale, block_q8_1 * mixed_q8_1) {
    extern __shared__ char smem_k3_old[];
    const int nb = n_lo / QK8_1;
    const int lane = threadIdx.x % WARP_SIZE;
    const int w_id = threadIdx.x / WARP_SIZE;
    const int w_cnt = blockDim.x / WARP_SIZE;
    float * s_out = (float *) smem_k3_old;
    block_q8_1 * s_lo = (block_q8_1 *) (s_out + (mixed_q8_1 ? (size_t) T * QK8_1 : 0));
    for (int b = w_id; b < T * nb; b += w_cnt) {
        const float v = lo[(size_t) b * QK8_1 + lane];
        const float amax = wmax<QK8_1>(fabsf(v));
        const float d = amax / 127.0f;
        const float inv_d = amax == 0.0f ? 0.0f : 127.0f / amax;
        s_lo[b].qs[lane] = (int8_t) (amax == 0.0f ? 0 : __float2int_rn(v * inv_d));
        if (lane == 0) s_lo[b].ds = make_half2(__float2half(d), __float2half(0.0f));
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
        for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll 2
        for (int ib = 0; ib < nb; ++ib) {
            const float dw = __half2float(wr[ib].d);
            const int   wi = get_int_b2(wr[ib].qs, k);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const block_q8_1 & xb = s_lo[t * nb + ib];
                const int xi = ((const int *) xb.qs)[k];
                const float dx = __low2float(xb.ds);
                acc[t] = fmaf(dw * dx, (float) dp4a(wi, xi, 0), acc[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[t] = wsum<8>(acc[t]);
            float m = (c < hc && k == 0) ? xn[((size_t) t * hc + c) * n_embd + e] / (1.0f + expf(-acc[t])) : 0.0f;
            m += __shfl_xor(m, 8, WARP_SIZE);
            m += __shfl_xor(m, 16, WARP_SIZE);
            if (lane == 0) {
                const float val = scale * m;
                mixed[(size_t) t * n_embd + e] = val;
                if (mixed_q8_1) s_out[t * QK8_1 + w_id] = val;
            }
        }
    }
    if (mixed_q8_1) {
        __syncthreads();
        if (w_id < T) {
            const float v    = s_out[w_id * QK8_1 + lane];
            const float amax = wmax<QK8_1>(fabsf(v));
            const float sum  = wsum<QK8_1>(v);
            const float d    = amax / 127.0f;
            block_q8_1 & y = mixed_q8_1[((size_t) w_id * n_embd + blockIdx.x * QK8_1) / QK8_1];
            y.qs[lane] = amax == 0.0f ? 0 : roundf(v / d);
            if (lane == 0) y.ds = make_half2(d, sum);
        }
    }
}

// ------------------------------------------------------------------ K3 candidate: CANDIDATE_K3 below
#include "hcbench_k3new.inc"

// ------------------------------------------------------------------ K2 old
constexpr int K2W = 4;
template <int T>
static __global__ void k2_old(const void * wa, const void * wb, const block_q8_1 * xq8,
        float * out_a, float * out_b, int n_in, int n_a, int n_b, float s, float b) {
    __shared__ float partial[K2W][T];
    const int row = blockIdx.x, tid = threadIdx.x;
    const int nb   = n_in / QK8_0;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int grp  = tid >> 3;
    const int sub  = tid & 7;
    constexpr int N_GRPS = K2W * (WARP_SIZE / 8);
    const size_t rb = (size_t) nb * sizeof(block_q8_0);
    const char * wrow = row < n_a ? (const char *) wa + (size_t) row * rb : (const char *) wb + (size_t) (row - n_a) * rb;
    const block_q8_0 * w = (const block_q8_0 *) wrow;
    float acc[T] = { 0.0f };
    for (int ib = grp; ib < nb; ib += N_GRPS) {
        const float dw = __half2float(w[ib].d);
        const int   wi = get_int_b2(w[ib].qs, sub);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1 & xb = xq8[(size_t) t * nb + ib];
            const int xi = ((const int *) xb.qs)[sub];
            const float dx = __low2float(xb.ds);
            acc[t] = fmaf(dw * dx, (float) dp4a(wi, xi, 0), acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = wsum(acc[t]);
        if (lane == 0) partial[warp][t] = v;
    }
    __syncthreads();
    if (tid < T) {
        const int t = tid;
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < K2W; ++k) v += partial[k][t];
        if (row < n_a) out_a[(size_t) t * n_a + row] = v;
        else { const float y = v * s + b; out_b[(size_t) t * n_b + row - n_a] = y / (1.0f + expf(-y)); }
    }
}

#include "hcbench_k2new.inc"

// ------------------------------------------------------------------ harness
static void fill_q8_0(void * p, size_t nblk, unsigned seed) {
    std::vector<block_q8_0> h(nblk);
    srand(seed);
    for (auto & b : h) { b.d = __float2half(0.001f + (rand() % 100) * 1e-5f); for (auto & q : b.qs) q = (int8_t) (rand() % 255 - 127); }
    CK(hipMemcpy(p, h.data(), nblk * sizeof(block_q8_0), hipMemcpyHostToDevice));
}
static void fill_f32(float * p, size_t n, unsigned seed, float sc) {
    std::vector<float> h(n);
    srand(seed);
    for (auto & v : h) v = ((rand() % 2001) - 1000) * sc / 1000.0f;
    CK(hipMemcpy(p, h.data(), n * sizeof(float), hipMemcpyHostToDevice));
}

static void setup() {
    const size_t nb3 = (size_t) HC * N_EMBD * (N_LO / QK8_0);
    const size_t nb2a = (size_t) N_A * (N_IN / QK8_0), nb2b = (size_t) N_B * (N_IN / QK8_0);
    for (int i = 0; i < NCOPY; ++i) {
        CK(hipMalloc(&W3[i], nb3 * 34)); fill_q8_0(W3[i], nb3, 1 + i);
        CK(hipMalloc(&W2A[i], nb2a * 34)); fill_q8_0(W2A[i], nb2a, 100 + i);
        CK(hipMalloc(&W2B[i], nb2b * 34)); fill_q8_0(W2B[i], nb2b, 200 + i);
    }
    CK(hipMalloc(&d_lo, (size_t) T * N_LO * 4)); fill_f32(d_lo, (size_t) T * N_LO, 7, 3.0f);
    CK(hipMalloc(&d_xn, (size_t) T * HC * N_EMBD * 4)); fill_f32(d_xn, (size_t) T * HC * N_EMBD, 8, 1.0f);
    for (int k = 0; k < 2; ++k) {
        CK(hipMalloc(&d_mix[k], (size_t) T * N_EMBD * 4));
        CK(hipMalloc(&d_mq[k], (size_t) T * N_EMBD / 32 * 36));
        CK(hipMalloc(&d_oa[k], (size_t) T * N_A * 4));
        CK(hipMalloc(&d_ob[k], (size_t) T * N_B * 4));
    }
    // xq8: quantized random activations
    std::vector<block_q8_1> hx((size_t) T * N_IN / 32);
    srand(9);
    for (auto & b : hx) { b.ds = make_half2(__float2half(0.01f), __float2half(0.0f)); for (auto & q : b.qs) q = (int8_t) (rand() % 255 - 127); }
    CK(hipMalloc(&d_xq8, hx.size() * 36));
    CK(hipMemcpy(d_xq8, hx.data(), hx.size() * 36, hipMemcpyHostToDevice));
}

static void l_k3_old(int i, hipStream_t s) {
    const size_t smem = (size_t) T * (32 * 4 + (N_LO / 32) * 36);
    k3_old<T><<<N_EMBD / 32, 1024, smem, s>>>(W3[i % NCOPY], d_lo, d_xn, d_mix[0], N_LO, N_EMBD, HC, 0.5f, d_mq[0]);
}
static void l_k2_old(int i, hipStream_t s) {
    k2_old<T><<<N_A + N_B, K2W * WARP_SIZE, 0, s>>>(W2A[i % NCOPY], W2B[i % NCOPY], d_xq8, d_oa[0], d_ob[0], N_IN, N_A, N_B, 0.7f, 0.1f);
}

static void run_all(hipStream_t s) {
    const double b3 = (double) HC * N_EMBD * (N_LO / 32) * 34, b2 = (double) (N_A + N_B) * (N_IN / 32) * 34;
    bench("K3 old", 500, l_k3_old, s, b3);
    run_k3_new(s, b3);
    bench("K2 old", 500, l_k2_old, s, b2);
    run_k2_new(s, b2);
}

static double maxrel(const float * a, const float * b, size_t n) {
    std::vector<float> ha(n), hb(n);
    CK(hipMemcpy(ha.data(), a, n * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(hb.data(), b, n * 4, hipMemcpyDeviceToHost));
    double m = 0, sc = 0;
    for (size_t i = 0; i < n; ++i) { sc = fmax(sc, fabs(ha[i])); }
    for (size_t i = 0; i < n; ++i) { m = fmax(m, fabs(ha[i] - hb[i])); }
    return m / (sc > 0 ? sc : 1);
}
static void check() {
    l_k3_old(0, 0); l_k2_old(0, 0);
    check_new();
    CK(hipDeviceSynchronize());
    printf("K3 mixed maxrel %.2e  K2 a %.2e b %.2e\n", maxrel(d_mix[0], d_mix[1], (size_t) T * N_EMBD),
           maxrel(d_oa[0], d_oa[1], (size_t) T * N_A), maxrel(d_ob[0], d_ob[1], (size_t) T * N_B));
    std::vector<block_q8_1> q0((size_t) T * N_EMBD / 32), q1(q0.size());
    CK(hipMemcpy(q0.data(), d_mq[0], q0.size() * 36, hipMemcpyDeviceToHost));
    CK(hipMemcpy(q1.data(), d_mq[1], q1.size() * 36, hipMemcpyDeviceToHost));
    int diff = 0;
    for (size_t i = 0; i < q0.size(); ++i) for (int j = 0; j < 32; ++j) diff += abs(q0[i].qs[j] - q1[i].qs[j]) > 1;
    printf("K3 q8_1 qs off by >1: %d\n", diff);
}
