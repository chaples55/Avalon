// K2 candidates. v2 = the production v2b kernel (8 rows x 1/SPLIT of n_in per workgroup, LDS staging, last-WG epilogue).
constexpr int K2R = 8, K2V2_THREADS = K2R * K2W * WARP_SIZE, K2_MAXRG = 128, K2_MAXS = 8;
static __device__ float    g_k2_part[K2_MAXS * K2_MAXRG * K2R * 8];
static __device__ unsigned g_k2_cnt[K2_MAXRG];
static int g_split = 4;

template <int T>
static __global__ void __launch_bounds__(K2V2_THREADS, 1) k2_v2(const void * wa, const void * wb, const block_q8_1 * xq8,
        float * out_a, float * out_b, int n_in, int n_a, int n_b, float s, float b, int n_split) {
    extern __shared__ __align__(16) char smem_k2v2[];
    const int blk = blockIdx.x;
    const int nb = n_in / QK8_0, nbs = nb / n_split, rg = blk / n_split, sl = blk % n_split, row0 = rg * K2R;
    const int nr = min(K2R, n_a + n_b - row0);
    const int sw_bytes = nbs * (int) sizeof(block_q8_0);
    char * s_w = smem_k2v2;
    block_q8_1 * s_x = (block_q8_1 *) (s_w + K2R * sw_bytes);
    __shared__ float partial[K2R][K2W][T];
    __shared__ bool last;
    const size_t rb = (size_t) nb * sizeof(block_q8_0);
    copy16_segs(s_w, [&](int r) {
        const int row = row0 + r;
        const char * src = row < n_a ? (const char *) wa + (size_t) row * rb : (const char *) wb + (size_t) (row - n_a) * rb;
        return src + (size_t) sl * sw_bytes;
    }, nr, sw_bytes / 16);
    copy16_segs((char *) s_x, [&](int t) { return (const char *) (xq8 + (size_t) t * nb + (size_t) sl * nbs); }, T, nbs * 36 / 16);
    __syncthreads();
    const int tid = threadIdx.x, r = tid / (K2W * WARP_SIZE), rt = tid % (K2W * WARP_SIZE);
    const int lane = rt % WARP_SIZE, warp = rt / WARP_SIZE, grp = rt >> 3, sub = rt & 7;
    constexpr int N_GRPS = K2W * (WARP_SIZE / 8);
    float acc[T] = { 0.0f };
    if (r < nr) {
        const block_q8_0 * w = (const block_q8_0 *) (s_w + r * sw_bytes);
        for (int ib = grp; ib < nbs; ib += N_GRPS) {
            const float dw = __half2float(w[ib].d);
            const int   wi = get_int_b2(w[ib].qs, sub);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const block_q8_1 & xb = s_x[t * nbs + ib];
                acc[t] = fmaf(dw * __low2float(xb.ds), (float) dp4a(wi, ((const int *) xb.qs)[sub], 0), acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) { const float v = wsum(acc[t]); if (lane == 0) partial[r][warp][t] = v; }
    __syncthreads();
    if (tid < K2R * T) {
        const int rr = tid / T, t = tid % T;
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < K2W; ++k) v += partial[rr][k][t];
        g_k2_part[((size_t) (sl * K2_MAXRG + rg) * K2R + rr) * 8 + t] = v;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = __hip_atomic_fetch_add(&g_k2_cnt[rg], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == (unsigned) n_split - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid < nr * T) {
        const int rr = tid / T, t = tid % T;
        float v = 0.0f;
        for (int k = 0; k < n_split; ++k)
            v += __hip_atomic_load(&g_k2_part[((size_t) (k * K2_MAXRG + rg) * K2R + rr) * 8 + t], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const int row = row0 + rr;
        if (row < n_a) out_a[(size_t) t * n_a + row] = v;
        else { const float y = v * s + b; out_b[(size_t) t * n_b + row - n_a] = y / (1.0f + expf(-y)); }
    }
    if (tid == 0) g_k2_cnt[rg] = 0;
}

static void l_k2_v2(int i, hipStream_t s) {
    const int nbs = N_IN / 32 / g_split;
    const size_t smem = (size_t) K2R * nbs * 34 + (size_t) T * nbs * 36;
    const int n_rg = (N_A + N_B + K2R - 1) / K2R;
    k2_v2<T><<<n_rg * g_split, K2V2_THREADS, smem, s>>>(W2A[i % NCOPY], W2B[i % NCOPY], d_xq8, d_oa[1], d_ob[1], N_IN, N_A, N_B, 0.7f, 0.1f, g_split);
}

// K2 mr: a WG of WARPS warps computes R rows, groups of 8 lanes striding over the blocks as before; the activation (T
// words + scales) of a block read once (L1) and used for the R rows
template <int T, int R, int WARPS>
static __global__ void __launch_bounds__(WARPS * WARP_SIZE) k2_mr(const void * wa, const void * wb, const block_q8_1 * xq8,
        float * out_a, float * out_b, int n_in, int n_a, int n_b, float s, float b) {
    __shared__ float partial[WARPS][R][T];
    const int row0 = blockIdx.x * R, tid = threadIdx.x;
    const int nb   = n_in / QK8_0;
    const int lane = tid % WARP_SIZE, warp = tid / WARP_SIZE, grp = tid >> 3, sub = tid & 7;
    constexpr int N_GRPS = WARPS * (WARP_SIZE / 8);
    const size_t rb = (size_t) nb * sizeof(block_q8_0);
    const char * wrow[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, n_a + n_b - 1);
        wrow[r] = row < n_a ? (const char *) wa + (size_t) row * rb : (const char *) wb + (size_t) (row - n_a) * rb;
    }
    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.0f;
    for (int ib = grp; ib < nb; ib += N_GRPS) {
        int xi[T]; float dx[T];
#pragma unroll
        for (int t = 0; t < T; ++t) { const block_q8_1 & xb = xq8[(size_t) t * nb + ib]; xi[t] = ((const int *) xb.qs)[sub]; dx[t] = __low2float(xb.ds); }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const block_q8_0 & bw = ((const block_q8_0 *) wrow[r])[ib];
            const float dw = __half2float(bw.d);
            const int   wi = get_int_b2(bw.qs, sub);
#pragma unroll
            for (int t = 0; t < T; ++t) acc[r][t] = fmaf(dw * dx[t], (float) dp4a(wi, xi[t], 0), acc[r][t]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) { const float v = wsum(acc[r][t]); if (lane == 0) partial[warp][r][t] = v; }
    __syncthreads();
    if (tid < R * T) {
        const int r = tid / T, t = tid % T, row = row0 + r;
        if (row < n_a + n_b) {
            float v = 0.0f;
#pragma unroll
            for (int k = 0; k < WARPS; ++k) v += partial[k][r][t];
            if (row < n_a) out_a[(size_t) t * n_a + row] = v;
            else { const float y = v * s + b; out_b[(size_t) t * n_b + row - n_a] = y / (1.0f + expf(-y)); }
        }
    }
}
template <int R, int WARPS> static void l_k2_mr(int i, hipStream_t s) {
    k2_mr<T, R, WARPS><<<(N_A + N_B + R - 1) / R, WARPS * WARP_SIZE, 0, s>>>(W2A[i % NCOPY], W2B[i % NCOPY], d_xq8, d_oa[1], d_ob[1], N_IN, N_A, N_B, 0.7f, 0.1f);
}

static void run_k2_new(hipStream_t s, double b2) {
    bench("K2 mr R1 W8", 500, l_k2_mr<1, 8>, s, b2);
    bench("K2 mr R1 W16", 500, l_k2_mr<1, 16>, s, b2);
    bench("K2 mr R2 W8", 500, l_k2_mr<2, 8>, s, b2);
    bench("K2 mr R2 W16", 500, l_k2_mr<2, 16>, s, b2);
    bench("K2 mr R3 W8", 500, l_k2_mr<3, 8>, s, b2);
    bench("K2 mr R4 W16", 500, l_k2_mr<4, 16>, s, b2);
    for (int sp : {4}) { if (sp) break;
        g_split = sp;
        char nm[64]; snprintf(nm, sizeof nm, "K2 v2 split %d", sp);
        bench(nm, 500, l_k2_v2, s, b2);
    }
    g_split = 4;
}

static void (*g_k2_check)(int, hipStream_t) = l_k2_mr<4, 8>;
static void check_new() { g_k3_check(0, 0); g_k2_check(0, 0); }
