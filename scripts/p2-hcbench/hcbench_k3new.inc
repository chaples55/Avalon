// K3 candidates. v2 = the production v2b kernel (weights staged in LDS).
constexpr int K3E = 32;

template <typename F>
static __device__ __forceinline__ void copy16_segs(char * dst, F seg_src, int n_seg, int seg16) {
    const int n = n_seg * seg16;
    for (int base = threadIdx.x; base < n; base += 4 * blockDim.x) {
        int4 v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {   // unconditional (index clamped): no branch between the loads
            const int i = min(base + j * (int) blockDim.x, n - 1);
            const int s = i / seg16;
            v[j] = ((const int4 *) seg_src(s))[i - s * seg16];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = base + j * blockDim.x;
            if (i < n) ((int4 *) dst)[i] = v[j];
        }
    }
}

template <int T, int MODE = 0>   // MODE 1: no weight copy (compute on whatever LDS holds); 2: no compute loop
static __global__ void __launch_bounds__(K3E * WARP_SIZE, 1) k3_v2(
        const void * w, const float * lo, const float * xn, float * mixed,
        int n_lo, int n_embd, int hc, float scale, block_q8_1 * mixed_q8_1) {
    extern __shared__ __align__(16) char smem_k3v2[];
    const int nb = n_lo / QK8_1;
    const int rb = nb * (int) sizeof(block_q8_0);
    const int lane = threadIdx.x % WARP_SIZE;
    const int w_id = threadIdx.x / WARP_SIZE;
    const int e0 = blockIdx.x * K3E;
    char * s_w = smem_k3v2;
    block_q8_1 * s_lo = (block_q8_1 *) (s_w + (size_t) hc * K3E * rb);
    float * s_out = (float *) (s_lo + T * nb);
    constexpr int LOV = 3;
    float lo_v[LOV];
#pragma unroll
    for (int j = 0; j < LOV; ++j) { const int b = w_id + j * K3E; lo_v[j] = b < T * nb ? lo[(size_t) b * QK8_1 + lane] : 0.0f; }
    if (MODE != 1) copy16_segs(s_w, [&](int c) { return (const char *) w + ((size_t) c * n_embd + e0) * rb; }, hc, K3E * rb / 16);
    const auto quant = [&](int b, float v) {
        const float amax = wmax<QK8_1>(fabsf(v));
        const float d = amax / 127.0f;
        const float inv_d = amax == 0.0f ? 0.0f : 127.0f / amax;
        s_lo[b].qs[lane] = (int8_t) (amax == 0.0f ? 0 : __float2int_rn(v * inv_d));
        if (lane == 0) s_lo[b].ds = make_half2(__float2half(d), __float2half(0.0f));
    };
#pragma unroll
    for (int j = 0; j < LOV; ++j) { const int b = w_id + j * K3E; if (b < T * nb) quant(b, lo_v[j]); }
    for (int b = w_id + LOV * K3E; b < T * nb; b += K3E) quant(b, lo[(size_t) b * QK8_1 + lane]);
    __syncthreads();
    const int e = e0 + w_id;
    const int c = lane >> 3;
    const int k = lane & 7;
    const block_q8_0 * wr = (const block_q8_0 *) (s_w + ((size_t) min(c, hc - 1) * K3E + w_id) * rb);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll 2
    for (int ib = 0; ib < (MODE == 2 ? 0 : nb); ++ib) {
        const float dw = __half2float(wr[ib].d);
        // two 16-bit LDS reads: the compiler otherwise merges them into one misaligned 32-bit read (slow on gfx11)
        const volatile uint16_t * q16 = (const volatile uint16_t *) wr[ib].qs;
        const int   wi = (int) ((uint32_t) q16[2*k] | ((uint32_t) q16[2*k + 1] << 16));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1 & xb = s_lo[t * nb + ib];
            acc[t] = fmaf(dw * __low2float(xb.ds), (float) dp4a(wi, ((const int *) xb.qs)[k], 0), acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = wsum<8>(acc[t]);
        float m = (c < hc && k == 0) ? xn[((size_t) t * hc + c) * n_embd + e] / (1.0f + expf(-acc[t])) : 0.0f;
        m += __shfl_xor(m, 8, WARP_SIZE);
        m += __shfl_xor(m, 16, WARP_SIZE);
        if (lane == 0) { const float val = scale * m; mixed[(size_t) t * n_embd + e] = val; s_out[t * K3E + w_id] = val; }
    }
    if (mixed_q8_1) {
        __syncthreads();
        if (w_id < T) {
            const float v    = s_out[w_id * QK8_1 + lane];
            const float amax = wmax<QK8_1>(fabsf(v));
            const float sum  = wsum<QK8_1>(v);
            const float d    = amax / 127.0f;
            block_q8_1 & y = mixed_q8_1[((size_t) w_id * n_embd + e0) / QK8_1];
            y.qs[lane] = amax == 0.0f ? 0 : roundf(v / d);
            if (lane == 0) y.ds = make_half2(d, sum);
        }
    }
}

static size_t k3v2_smem() { return (size_t) HC * K3E * (N_LO / 32) * 34 + (size_t) T * (N_LO / 32) * 36 + (size_t) T * K3E * 4; }
static void l_k3_v2(int i, hipStream_t s) {
    k3_v2<T><<<N_EMBD / K3E, K3E * WARP_SIZE, k3v2_smem(), s>>>(W3[i % NCOPY], d_lo, d_xn, d_mix[1], N_LO, N_EMBD, HC, 0.5f, d_mq[1]);
}

// copy only: the staging of the weights, nothing else (E outputs per WG, E warps)
template <int E>
static __global__ void __launch_bounds__(E * WARP_SIZE, 1) k3_copyonly(const void * w, float * out, int n_embd, int hc, int rb) {
    extern __shared__ __align__(16) char smem_cp[];
    const int e0 = blockIdx.x * E;
    copy16_segs(smem_cp, [&](int c) { return (const char *) w + ((size_t) c * n_embd + e0) * rb; }, hc, E * rb / 16);
    __syncthreads();
    if (threadIdx.x == 0) out[blockIdx.x] = ((const float *) smem_cp)[blockIdx.x % 64];
}
// plain global reads, no LDS: each thread reads int4 of the WG's range, sums the words (bandwidth reference)
template <int E>
static __global__ void __launch_bounds__(E * WARP_SIZE, 1) k3_readonly(const void * w, float * out, int n_embd, int hc, int rb) {
    const int e0 = blockIdx.x * E;
    int acc = 0;
    const int seg16 = E * rb / 16;
    for (int c = 0; c < hc; ++c) {
        const int4 * p = (const int4 *) ((const char *) w + ((size_t) c * n_embd + e0) * rb);
        for (int i = threadIdx.x; i < seg16; i += blockDim.x) { const int4 v = p[i]; acc += v.x ^ v.y ^ v.z ^ v.w; }
    }
    if (acc == 0x12345678) out[blockIdx.x] = 1.0f;
}
template <int E> static void l_cp(int i, hipStream_t s) {
    k3_copyonly<E><<<N_EMBD / E, E * WARP_SIZE, (size_t) HC * E * 340, s>>>(W3[i % NCOPY], d_mix[1], N_EMBD, HC, 340);
}
template <int E> static void l_rd(int i, hipStream_t s) {
    k3_readonly<E><<<N_EMBD / E, E * WARP_SIZE, 0, s>>>(W3[i % NCOPY], d_mix[1], N_EMBD, HC, 340);
}
static void l_rd_flat(int i, hipStream_t s) {   // whole buffer as int4, 4 per thread, many WGs
    const int n16 = HC * N_EMBD * 340 / 16;
    k3_readonly<8><<<(n16 + 1023) / 1024, 256, 0, s>>>(W3[i % NCOPY], d_mix[1], 1, 1, 16 * 1024);   // E*rb/16 = 8*16384/16
}

// K3 pf: the old kernel, NB (= n_lo / 32) a template parameter, each lane's weights (NB scales, NB ints) loaded into
// registers before any product: one memory round trip per wave instead of NB / 2
template <int T, int NB>
static __global__ void __launch_bounds__(1024, 1) k3_pf(
        const void * w, const float * lo, const float * xn, float * mixed,
        int n_lo, int n_embd, int hc, float scale, block_q8_1 * mixed_q8_1) {
    extern __shared__ char smem_k3_pf[];
    const int lane = threadIdx.x % WARP_SIZE;
    const int w_id = threadIdx.x / WARP_SIZE;
    const int w_cnt = blockDim.x / WARP_SIZE;
    const int e = blockIdx.x * w_cnt + w_id;
    const int c = lane >> 3;
    const int k = lane & 7;
    // the weights first: their loads overlap lo's quantization
    float dw[NB];
    int   wi[NB];
    if (e < n_embd) {
        const size_t rb = (size_t) NB * sizeof(block_q8_0);
        const block_q8_0 * wr = (const block_q8_0 *) ((const char *) w + ((size_t) (e + min(c, hc - 1) * n_embd)) * rb);
#pragma unroll
        for (int ib = 0; ib < NB; ++ib) {
            dw[ib] = __half2float(wr[ib].d);
            wi[ib] = get_int_b2(wr[ib].qs, k);
        }
    }
    float * s_out = (float *) smem_k3_pf;
    block_q8_1 * s_lo = (block_q8_1 *) (s_out + (mixed_q8_1 ? (size_t) T * QK8_1 : 0));
    for (int b = w_id; b < T * NB; b += w_cnt) {
        const float v = lo[(size_t) b * QK8_1 + lane];
        const float amax = wmax<QK8_1>(fabsf(v));
        const float d = amax / 127.0f;
        const float inv_d = amax == 0.0f ? 0.0f : 127.0f / amax;
        s_lo[b].qs[lane] = (int8_t) (amax == 0.0f ? 0 : __float2int_rn(v * inv_d));
        if (lane == 0) s_lo[b].ds = make_half2(__float2half(d), __float2half(0.0f));
    }
    __syncthreads();
    if (e < n_embd) {
        float acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll
        for (int ib = 0; ib < NB; ++ib) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const block_q8_1 & xb = s_lo[t * NB + ib];
                acc[t] = fmaf(dw[ib] * __low2float(xb.ds), (float) dp4a(wi[ib], ((const int *) xb.qs)[k], 0), acc[t]);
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
static void l_k3_pf(int i, hipStream_t s) {
    const size_t smem = (size_t) T * (32 * 4 + (N_LO / 32) * 36);
    k3_pf<T, N_LO / 32><<<N_EMBD / 32, 1024, smem, s>>>(W3[i % NCOPY], d_lo, d_xn, d_mix[1], N_LO, N_EMBD, HC, 0.5f, d_mq[1]);
}
// K3 mr: a warp computes R consecutive outputs (lanes: c = lane >> 3, k = lane & 7 as before), each activation word read
// from LDS once per (t, ib) and used for the R rows; WARPS warps per WG, R * WARPS = 32 outputs (one q8_1 block)
template <int T, int R>
static __global__ void __launch_bounds__(32 / R * WARP_SIZE) k3_mr(
        const void * w, const float * lo, const float * xn, float * mixed,
        int n_lo, int n_embd, int hc, float scale, block_q8_1 * mixed_q8_1) {
    constexpr int WARPS = 32 / R;
    extern __shared__ char smem_k3_mr[];
    const int nb = n_lo / QK8_1;
    const int lane = threadIdx.x % WARP_SIZE;
    const int w_id = threadIdx.x / WARP_SIZE;
    float * s_out = (float *) smem_k3_mr;
    block_q8_1 * s_lo = (block_q8_1 *) (s_out + (size_t) T * QK8_1);
    for (int b = w_id; b < T * nb; b += WARPS) {
        const float v = lo[(size_t) b * QK8_1 + lane];
        const float amax = wmax<QK8_1>(fabsf(v));
        const float d = amax / 127.0f;
        const float inv_d = amax == 0.0f ? 0.0f : 127.0f / amax;
        s_lo[b].qs[lane] = (int8_t) (amax == 0.0f ? 0 : __float2int_rn(v * inv_d));
        if (lane == 0) s_lo[b].ds = make_half2(__float2half(d), __float2half(0.0f));
    }
    __syncthreads();
    const int e0 = blockIdx.x * 32 + w_id * R;
    const int c = lane >> 3;
    const int k = lane & 7;
    const size_t rb = (size_t) nb * sizeof(block_q8_0);
    const block_q8_0 * wr = (const block_q8_0 *) ((const char *) w + ((size_t) (e0 + min(c, hc - 1) * n_embd)) * rb);
    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        int xi[T]; float dx[T];
#pragma unroll
        for (int t = 0; t < T; ++t) { const block_q8_1 & xb = s_lo[t * nb + ib]; xi[t] = ((const int *) xb.qs)[k]; dx[t] = __low2float(xb.ds); }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const block_q8_0 & bw = *(const block_q8_0 *) ((const char *) (wr + ib) + r * rb);
            const float dw = __half2float(bw.d);
            const int   wi = get_int_b2(bw.qs, k);
#pragma unroll
            for (int t = 0; t < T; ++t) acc[r][t] = fmaf(dw * dx[t], (float) dp4a(wi, xi[t], 0), acc[r][t]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int e = e0 + r;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float a = wsum<8>(acc[r][t]);
            float m = (c < hc && k == 0) ? xn[((size_t) t * hc + c) * n_embd + e] / (1.0f + expf(-a)) : 0.0f;
            m += __shfl_xor(m, 8, WARP_SIZE);
            m += __shfl_xor(m, 16, WARP_SIZE);
            if (lane == 0) {
                const float val = scale * m;
                mixed[(size_t) t * n_embd + e] = val;
                s_out[t * QK8_1 + w_id * R + r] = val;
            }
        }
    }
    if (mixed_q8_1) {
        __syncthreads();
        for (int t = w_id; t < T; t += WARPS) {
            const float v    = s_out[t * QK8_1 + lane];
            const float amax = wmax<QK8_1>(fabsf(v));
            const float sum  = wsum<QK8_1>(v);
            const float d    = amax / 127.0f;
            block_q8_1 & y = mixed_q8_1[((size_t) t * n_embd + blockIdx.x * QK8_1) / QK8_1];
            y.qs[lane] = amax == 0.0f ? 0 : roundf(v / d);
            if (lane == 0) y.ds = make_half2(d, sum);
        }
    }
}
template <int R> static void l_k3_mr(int i, hipStream_t s) {
    const size_t smem = (size_t) T * (32 * 4 + (N_LO / 32) * 36);
    k3_mr<T, R><<<N_EMBD / 32, 32 / R * WARP_SIZE, smem, s>>>(W3[i % NCOPY], d_lo, d_xn, d_mix[1], N_LO, N_EMBD, HC, 0.5f, d_mq[1]);
}

// K3 dw: the old mapping, weights read as aligned dwords by block pairs (68 bytes = 17 dwords, row starts 4-byte
// aligned): block 2j's word k = alignbit(dw[k+1], dw[k], 16), block 2j+1's word k = dw[9+k], scales in dw[0] lo, dw[8] hi
template <int T, int NB>
static __global__ void __launch_bounds__(1024, 1) k3_dw(
        const void * w, const float * lo, const float * xn, float * mixed,
        int n_lo, int n_embd, int hc, float scale, block_q8_1 * mixed_q8_1) {
    static_assert(NB % 2 == 0, "");
    extern __shared__ char smem_k3_dw[];
    const int lane = threadIdx.x % WARP_SIZE;
    const int w_id = threadIdx.x / WARP_SIZE;
    const int w_cnt = blockDim.x / WARP_SIZE;
    float * s_out = (float *) smem_k3_dw;
    block_q8_1 * s_lo = (block_q8_1 *) (s_out + (size_t) T * QK8_1);
    for (int b = w_id; b < T * NB; b += w_cnt) {
        const float v = lo[(size_t) b * QK8_1 + lane];
        const float amax = wmax<QK8_1>(fabsf(v));
        const float d = amax / 127.0f;
        const float inv_d = amax == 0.0f ? 0.0f : 127.0f / amax;
        s_lo[b].qs[lane] = (int8_t) (amax == 0.0f ? 0 : __float2int_rn(v * inv_d));
        if (lane == 0) s_lo[b].ds = make_half2(__float2half(d), __float2half(0.0f));
    }
    __syncthreads();
    const int e = blockIdx.x * w_cnt + w_id;
    const int c = lane >> 3;
    const int k = lane & 7;
    const size_t rb = (size_t) NB * sizeof(block_q8_0);
    const uint32_t * wr = (const uint32_t *) ((const char *) w + ((size_t) (e + min(c, hc - 1) * n_embd)) * rb);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll
    for (int j = 0; j < NB / 2; ++j) {
        const uint32_t * p = wr + 17 * j;
        const uint32_t a0 = p[k], a1 = p[k + 1], b0 = p[9 + k], s0 = p[0], s1 = p[8];
        const int wi0 = (int) __builtin_amdgcn_alignbit(a1, a0, 16);
        const int wi1 = (int) b0;
        const float d0 = __half2float(__ushort_as_half((unsigned short) (s0 & 0xffff)));
        const float d1 = __half2float(__ushort_as_half((unsigned short) (s1 >> 16)));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1 & x0 = s_lo[t * NB + 2 * j];
            const block_q8_1 & x1 = s_lo[t * NB + 2 * j + 1];
            acc[t] = fmaf(d0 * __low2float(x0.ds), (float) dp4a(wi0, ((const int *) x0.qs)[k], 0), acc[t]);
            acc[t] = fmaf(d1 * __low2float(x1.ds), (float) dp4a(wi1, ((const int *) x1.qs)[k], 0), acc[t]);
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
            s_out[t * QK8_1 + w_id] = val;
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
static void l_k3_dw(int i, hipStream_t s) {
    const size_t smem = (size_t) T * (32 * 4 + (N_LO / 32) * 36);
    k3_dw<T, N_LO / 32><<<N_EMBD / 32, 1024, smem, s>>>(W3[i % NCOPY], d_lo, d_xn, d_mix[1], N_LO, N_EMBD, HC, 0.5f, d_mq[1]);
}

static void l_empty(int i, hipStream_t s) {
    k3_readonly<8><<<1, 32, 0, s>>>(W3[0], d_mix[1], 1, 0, 16);
}

template <int MODE> static void l_k3_v2m(int i, hipStream_t s) {
    k3_v2<T, MODE><<<N_EMBD / K3E, K3E * WARP_SIZE, k3v2_smem(), s>>>(W3[i % NCOPY], d_lo, d_xn, d_mix[1], N_LO, N_EMBD, HC, 0.5f, d_mq[1]);
}
static void (*g_k3_check)(int, hipStream_t) = l_k3_dw;
static void run_k3_new(hipStream_t s, double b3) {
    bench("empty kernel", 500, l_empty, s, 0);
    bench("K3 dw", 500, l_k3_dw, s, b3);
    bench("K3 mr R=2", 500, l_k3_mr<2>, s, b3);
    bench("K3 read-only E8", 500, l_rd<8>, s, b3);
}
