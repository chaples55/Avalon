#include "tp-add-peer.cuh"
#include "moe-cache.cuh"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <time.h>
#include <mutex>

// Exchange memory owned by the CUDA/HIP backend (pinned, mapped, coherent host memory):
//   hdr   : tp_hdr (error report + optional GPU-side spin timing counters)
//   seq   : uint32 [2 ranks][n_max rows]
//   pay   : float  [2 ranks][2 parities][n_max rows][n_embd] (aligned to 64B)
struct tp_hdr {
    uint32_t err;          // 0 = fine; 1 = a wait ran out of time
    int32_t  rank;
    int32_t  row;
    uint32_t mine;
    uint32_t peer;
    uint32_t pad0[3];
    // GPU-side spin kernel tp_gpu_clock() stats per rank (100 MHz on HIP gfx1100 => 100 ticks/us)
    unsigned long long spin_write_ticks[2];
    unsigned long long spin_wait_ticks[2];
    unsigned long long spin_add_ticks[2];
    unsigned long long spin_total_ticks[2];
    unsigned long long spin_count[2];
    uint64_t pad1[4];
};

static std::mutex  g_tp_mu;
static void      * g_tp_mem    = nullptr;
static void      * g_tp_pay    = nullptr;
static size_t      g_tp_bytes  = 0;
static int64_t     g_tp_n_embd = 0;
static int64_t     g_tp_n_max  = 0;
// Dedicated double-buffered SDMA staging for large prefill exchanges (n_tokens > 32).
// Using hipMemcpyAsync D2H runs at ~14 GB/s (vs ~3.1 GB/s for shader nontemporal writes).
static void      * g_tp_eager_pay[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
static void      * g_tp_eager_dev[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
static half      * g_tp_eager_f16[2]    = {nullptr, nullptr};
static std::atomic<uint64_t> g_tp_eager_seq[2] = {{0}, {0}};
static uint64_t    g_tp_eager_local[2]  = {0, 0};

static inline size_t tp_hdr_aligned() {
    return (sizeof(tp_hdr) + 63) & ~(size_t) 63;
}
static inline size_t tp_seq_aligned(int64_t n_max) {
    return ((size_t) (2 * n_max) * sizeof(uint32_t) + 63) & ~(size_t) 63;
}

static tp_hdr   * tp_hdr_ptr() { return (tp_hdr *) g_tp_mem; }
static uint32_t * tp_seq_ptr() { return (uint32_t *) ((char *) g_tp_mem + tp_hdr_aligned()); }
static float    * tp_pay_ptr() {
    return g_tp_pay ? (float *) g_tp_pay : (float *) ((char *) g_tp_mem + tp_hdr_aligned() + tp_seq_aligned(g_tp_n_max));
}

bool ggml_backend_cuda_tp_init(int64_t n_embd, int64_t n_max) {
    std::lock_guard<std::mutex> lk(g_tp_mu);
    if (g_tp_mem) {
        return g_tp_n_embd == n_embd && g_tp_n_max == n_max;
    }
    const bool pay_noncoherent = !getenv("GGML_TP_PAY_NONCOHERENT") || atoi(getenv("GGML_TP_PAY_NONCOHERENT")) != 0;
    const size_t hdr_seq_bytes = tp_hdr_aligned() + tp_seq_aligned(n_max);
    const size_t pay_bytes     = (size_t) (4 * n_max * n_embd) * sizeof(float);
    const size_t mem_bytes     = pay_noncoherent ? hdr_seq_bytes : (hdr_seq_bytes + pay_bytes);
    void * mem = nullptr;
    void * pay = nullptr;
#if defined(GGML_USE_HIP)
    const hipError_t err = hipHostMalloc(&mem, mem_bytes, hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable);
    if (err != hipSuccess) {
        fprintf(stderr, "%s: hipHostMalloc(%zu) failed: %s\n", __func__, mem_bytes, hipGetErrorString(err));
        (void) hipGetLastError();
        return false;
    }
    if (pay_noncoherent) {
        const hipError_t perr = hipHostMalloc(&pay, pay_bytes, hipHostMallocMapped | hipHostMallocPortable);
        if (perr != hipSuccess) {
            fprintf(stderr, "%s: hipHostMalloc noncoherent pay(%zu) failed: %s\n", __func__, pay_bytes, hipGetErrorString(perr));
            (void) hipGetLastError();
            (void) hipHostFree(mem);
            return false;
        }
        memset(pay, 0, pay_bytes);
    }
#else
    const cudaError_t err = cudaHostAlloc(&mem, mem_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: cudaHostAlloc(%zu) failed: %s\n", __func__, mem_bytes, cudaGetErrorString(err));
        (void) cudaGetLastError();
        return false;
    }
    if (pay_noncoherent) {
        const cudaError_t perr = cudaHostAlloc(&pay, pay_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
        if (perr != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaFreeHost(mem);
            return false;
        }
        memset(pay, 0, pay_bytes);
    }
#endif
    memset(mem, 0, mem_bytes);
    g_tp_mem    = mem;
    g_tp_pay    = pay;
    g_tp_bytes  = mem_bytes + (pay ? pay_bytes : 0);
    g_tp_n_embd = n_embd;
    g_tp_n_max  = n_max;
    return true;
}

static bool tp_eager_ensure_locked(int dev_idx, int self_idx, bool need_f16) {
    const size_t slot_bytes = (size_t) g_tp_n_max * (size_t) g_tp_n_embd * sizeof(float);
    for (int r = 0; r < 2; ++r) {
        for (int p = 0; p < 2; ++p) {
            if (!g_tp_eager_pay[r][p]) {
                void * h = nullptr;
                void * d = nullptr;
#if defined(GGML_USE_HIP)
                if (hipHostMalloc(&h, slot_bytes, hipHostMallocMapped | hipHostMallocPortable) != hipSuccess ||
                    hipHostGetDevicePointer(&d, h, 0) != hipSuccess) {
                    (void) hipGetLastError();
                    return false;
                }
#else
                if (cudaHostAlloc(&h, slot_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                    cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
#endif
                g_tp_eager_pay[r][p] = h;
                g_tp_eager_dev[r][p] = d;
            }
        }
    }
    if (need_f16 && !g_tp_eager_f16[self_idx]) {
        ggml_cuda_set_device(dev_idx);
        const size_t f16_bytes = (size_t) g_tp_n_max * (size_t) g_tp_n_embd * sizeof(half);
        if (cudaMalloc((void **) &g_tp_eager_f16[self_idx], f16_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    return true;
}

void ggml_backend_cuda_tp_reset(void) {
    std::lock_guard<std::mutex> lk(g_tp_mu);
    if (g_tp_mem) {
        memset(g_tp_mem, 0, tp_hdr_aligned() + tp_seq_aligned(g_tp_n_max));
    }
    g_tp_eager_seq[0].store(0, std::memory_order_relaxed);
    g_tp_eager_seq[1].store(0, std::memory_order_relaxed);
    g_tp_eager_local[0] = 0;
    g_tp_eager_local[1] = 0;
}

static bool tp_time_enabled() {
    static const bool on = getenv("GGML_TP_TIME") && atoi(getenv("GGML_TP_TIME")) != 0;
    return on;
}

static void tp_maybe_report_spin_stats() {
    if (!tp_time_enabled() || !g_tp_mem) {
        return;
    }
    static std::mutex rep_mu;
    static unsigned long long last_cnt[2] = {0, 0};
    static unsigned long long last_w[2]   = {0, 0};
    static unsigned long long last_s[2]   = {0, 0};
    static unsigned long long last_a[2]   = {0, 0};
    static unsigned long long last_t[2]   = {0, 0};
    static const unsigned long long stride = getenv("GGML_TP_TIME_N") ? (unsigned long long) std::max(1, atoi(getenv("GGML_TP_TIME_N"))) : 96ull;
    std::lock_guard<std::mutex> lk(rep_mu);
    volatile tp_hdr * h = tp_hdr_ptr();
    for (int r = 0; r < 2; ++r) {
        const unsigned long long c = h->spin_count[r];
        if (c - last_cnt[r] >= stride) {
            const unsigned long long dc = c - last_cnt[r];
            const unsigned long long dw = h->spin_write_ticks[r] - last_w[r];
            const unsigned long long ds = h->spin_wait_ticks[r]  - last_s[r];
            const unsigned long long da = h->spin_add_ticks[r]   - last_a[r];
            const unsigned long long dt = h->spin_total_ticks[r] - last_t[r];
            last_cnt[r] = c;
            last_w[r]   = h->spin_write_ticks[r];
            last_s[r]   = h->spin_wait_ticks[r];
            last_a[r]   = h->spin_add_ticks[r];
            last_t[r]   = h->spin_total_ticks[r];
#if defined(GGML_USE_HIP)
            const double ticks_per_us = 100.0; // gfx1100 s_memrealtime clock is 100 MHz
#else
            const double ticks_per_us = 1000.0;
#endif
            const double inv = 1.0 / ((double) dc * ticks_per_us);
            fprintf(stderr, "tp spin: rank %d  n=%llu  write %.2f us, spin %.2f us, add %.2f us, total %.2f us\n",
                    r, dc, dw * inv, ds * inv, da * inv, dt * inv);
        }
    }
}

bool ggml_backend_cuda_tp_check(char * msg, size_t n) {
    if (!g_tp_mem) {
        return true;
    }
    tp_maybe_report_spin_stats();
    const volatile tp_hdr * h = tp_hdr_ptr();
    if (h->err == 0) {
        return true;
    }
    snprintf(msg, n, "tensor-parallel exchange: a wait ran out of time on rank %d, row %d (its seq %u, the peer's %u)",
             (int) h->rank, (int) h->row, (unsigned) h->mine, (unsigned) h->peer);
    return false;
}

uint32_t ggml_backend_cuda_tp_seq(int rank, int row) {
    if (!g_tp_mem || rank < 0 || rank > 1 || row < 0 || row >= g_tp_n_max) {
        return 0;
    }
    return ((volatile uint32_t *) tp_seq_ptr())[rank * g_tp_n_max + row];
}

static uint64_t tp_now_ms() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000ull + (uint64_t) ts.tv_nsec / 1000000ull;
}

static uint64_t tp_timeout_ms() {
    const char * env = getenv("GGML_TP_TIMEOUT_MS");
    return env ? (uint64_t) atoll(env) : 120000ull;
}

#if defined(GGML_USE_HIP)
typedef float    tp_f32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t tp_u32x4 __attribute__((ext_vector_type(4)));
#endif

static __global__ void tp_f32_to_f16_kernel(
        const float * __restrict__ src,
        half        * __restrict__ dst,
        const int n_embd) {
    const int r = blockIdx.x;
    const float4 * s4 = (const float4 *) (src + (size_t) r * n_embd);
    uint4        * d4 = (uint4 *)        (dst + (size_t) r * n_embd);
    const int n8 = n_embd / 8;
    for (int j = threadIdx.x; j < n8; j += blockDim.x) {
        const float4 a = s4[j * 2 + 0];
        const float4 b = s4[j * 2 + 1];
        half2 h0 = __floats2half2_rn(a.x, a.y);
        half2 h1 = __floats2half2_rn(a.z, a.w);
        half2 h2 = __floats2half2_rn(b.x, b.y);
        half2 h3 = __floats2half2_rn(b.z, b.w);
        uint4 pack;
        pack.x = *(uint32_t *) &h0;
        pack.y = *(uint32_t *) &h1;
        pack.z = *(uint32_t *) &h2;
        pack.w = *(uint32_t *) &h3;
        d4[j] = pack;
    }
}

template <bool use_fp16>
static __global__ void tp_eager_add_kernel(
        const float * __restrict__ self,
        float       * __restrict__ dst,
        const void  * __restrict__ peer_raw,
        const int n_embd,
        const int row0,
        const int ok) {
    const int r   = blockIdx.x;
    const int row = row0 + r;
    const int tid = threadIdx.x;
    const float * src_row = self + (size_t) row * n_embd;
    float       * out_row = dst  + (size_t) row * n_embd;
    if constexpr (use_fp16) {
        const half * peer_row = (const half *) peer_raw + (size_t) r * n_embd;
        const int n8 = n_embd / 8;
        for (int j = tid; j < n8; j += blockDim.x) {
            float4 a = ((const float4 *) src_row)[j * 2 + 0];
            float4 b = ((const float4 *) src_row)[j * 2 + 1];
            if (ok) {
#if defined(GGML_USE_HIP)
                const tp_u32x4 v = __builtin_nontemporal_load(((const tp_u32x4 *) peer_row) + j);
                uint4 pack = {v[0], v[1], v[2], v[3]};
#else
                const uint4 pack = ((const uint4 *) peer_row)[j];
#endif
                half2 h0, h1, h2, h3;
                *(uint32_t *) &h0 = pack.x;
                *(uint32_t *) &h1 = pack.y;
                *(uint32_t *) &h2 = pack.z;
                *(uint32_t *) &h3 = pack.w;
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                const float2 f2 = __half22float2(h2);
                const float2 f3 = __half22float2(h3);
                a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
                b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
            }
            ((float4 *) out_row)[j * 2 + 0] = a;
            ((float4 *) out_row)[j * 2 + 1] = b;
        }
    } else {
        const float * peer_row = (const float *) peer_raw + (size_t) r * n_embd;
        const int n4 = n_embd / 4;
        for (int j = tid; j < n4; j += blockDim.x) {
            float4 a = ((const float4 *) src_row)[j];
            if (ok) {
#if defined(GGML_USE_HIP)
                const tp_f32x4 p = __builtin_nontemporal_load(((const tp_f32x4 *) peer_row) + j);
                a.x += p[0]; a.y += p[1]; a.z += p[2]; a.w += p[3];
#else
                const float4 p = ((const float4 *) peer_row)[j];
                a.x += p.x; a.y += p.y; a.z += p.z; a.w += p.w;
#endif
            }
            ((float4 *) out_row)[j] = a;
        }
    }
}

// ---- Eager (host-wait) kernels: used on first uncaptured warmup pass (avoids rocBLAS lazy loader deadlock)
// and on large prefill chunks (> capture limit). Vectorized 16B nontemporal transfers.
template <bool use_fp16>
static __global__ void tp_publish_kernel(
        const float * __restrict__ self,
        uint32_t    * seq,
        void        * pay_raw,
        const int n_embd,
        const int n_max,
        const int row0,
        const int self_idx) {
    const int r   = blockIdx.x;
    const int row = row0 + r;
    const int tid = threadIdx.x;

    __shared__ uint32_t s_mine;
    if (tid == 0) {
        s_mine = ((volatile uint32_t *) seq)[self_idx * n_max + r] + 1;
    }
    __syncthreads();
    const uint32_t mine   = s_mine;
    const int      parity = (int) (mine & 1);

    const float * src_row = self + (size_t) row * n_embd;
    if constexpr (use_fp16) {
        half * my_pay = (half *) pay_raw + ((size_t) (self_idx * 2 + parity) * n_max + r) * n_embd;
        const int n8 = n_embd / 8;
        for (int j = tid; j < n8; j += blockDim.x) {
            const float4 a = ((const float4 *) src_row)[j * 2 + 0];
            const float4 b = ((const float4 *) src_row)[j * 2 + 1];
            half2 h0 = __floats2half2_rn(a.x, a.y);
            half2 h1 = __floats2half2_rn(a.z, a.w);
            half2 h2 = __floats2half2_rn(b.x, b.y);
            half2 h3 = __floats2half2_rn(b.z, b.w);
            uint4 pack;
            pack.x = *(uint32_t *) &h0;
            pack.y = *(uint32_t *) &h1;
            pack.z = *(uint32_t *) &h2;
            pack.w = *(uint32_t *) &h3;
            ((uint4 *) my_pay)[j] = pack;
        }
    } else {
        float * my_pay = (float *) pay_raw + ((size_t) (self_idx * 2 + parity) * n_max + r) * n_embd;
        const int n4 = n_embd / 4;
        for (int j = tid; j < n4; j += blockDim.x) {
            ((float4 *) my_pay)[j] = ((const float4 *) src_row)[j];
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
#if defined(GGML_USE_HIP)
        __hip_atomic_store(&seq[self_idx * n_max + r], mine, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        ((volatile uint32_t *) seq)[self_idx * n_max + r] = mine;
        __threadfence_system();
#endif
    }
}

template <bool use_fp16>
static __global__ void tp_add_kernel(
        const float * __restrict__ self,
        float       * __restrict__ dst,
        const uint32_t * seq,
        const void     * pay_raw,
        const int n_embd,
        const int n_max,
        const int row0,
        const int self_idx,
        const int ok) {
    const int r   = blockIdx.x;
    const int row = row0 + r;
    const int tid = threadIdx.x;
    const float * src_row = self + (size_t) row * n_embd;
    float       * out_row = dst  + (size_t) row * n_embd;
    if (!ok) {
        const int n4 = n_embd / 4;
        for (int j = tid; j < n4; j += blockDim.x) {
            ((float4 *) out_row)[j] = ((const float4 *) src_row)[j];
        }
        return;
    }
    const uint32_t mine   = ((const volatile uint32_t *) seq)[self_idx * n_max + r];
    const int      parity = (int) (mine & 1);
    if constexpr (use_fp16) {
        const half * peer_pay = (const half *) pay_raw + ((size_t) ((1 - self_idx) * 2 + parity) * n_max + r) * n_embd;
        const int n8 = n_embd / 8;
        for (int j = tid; j < n8; j += blockDim.x) {
#if defined(GGML_USE_HIP)
            const tp_u32x4 v = __builtin_nontemporal_load(((const tp_u32x4 *) peer_pay) + j);
            uint4 pack = {v[0], v[1], v[2], v[3]};
#else
            const uint4 pack = ((const uint4 *) peer_pay)[j];
#endif
            half2 h0, h1, h2, h3;
            *(uint32_t *) &h0 = pack.x;
            *(uint32_t *) &h1 = pack.y;
            *(uint32_t *) &h2 = pack.z;
            *(uint32_t *) &h3 = pack.w;
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            const float2 f2 = __half22float2(h2);
            const float2 f3 = __half22float2(h3);
            float4 a = ((const float4 *) src_row)[j * 2 + 0];
            float4 b = ((const float4 *) src_row)[j * 2 + 1];
            a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
            b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
            ((float4 *) out_row)[j * 2 + 0] = a;
            ((float4 *) out_row)[j * 2 + 1] = b;
        }
    } else {
        const float * peer_pay = (const float *) pay_raw + ((size_t) ((1 - self_idx) * 2 + parity) * n_max + r) * n_embd;
        const int n4 = n_embd / 4;
        for (int j = tid; j < n4; j += blockDim.x) {
#if defined(GGML_USE_HIP)
            const tp_f32x4 a = ((const tp_f32x4 *) src_row)[j];
            const tp_f32x4 b = __builtin_nontemporal_load(((const tp_f32x4 *) peer_pay) + j);
            ((tp_f32x4 *) out_row)[j] = a + b;
#else
            const float4 a = ((const float4 *) src_row)[j];
            const float4 b = ((const float4 *) peer_pay)[j];
            ((float4 *) out_row)[j] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
#endif
        }
    }
}

// ---- Fused capture-safe GPU-spin kernel: runs inside captured HIP/CUDA graphs (zero host sync).
// All Tensile/rocBLAS modules were pre-loaded during eager warmup before capture.
static __device__ __forceinline__ uint64_t tp_gpu_clock() {
#if defined(GGML_USE_HIP)
    return (uint64_t) wall_clock64();
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return (uint64_t) t;
#endif
}

template <bool use_fp16, bool record_time>
static __global__ void tp_exchange_spin_kernel(
        const float * __restrict__ self,
        float       * __restrict__ dst,
        uint32_t    * seq,
        void        * pay_raw,
        tp_hdr      * hdr,
        const int n_embd,
        const int n_max,
        const int row0,
        const int self_idx,
        const uint64_t wait_ticks) {
    const int r   = blockIdx.x;
    const int row = row0 + r;
    const int tid = threadIdx.x;

    uint64_t t_start = 0, t_after_write = 0, t_after_spin = 0;
    if constexpr (record_time) {
        if (tid == 0 && r == 0) {
            t_start = tp_gpu_clock();
        }
    }

    __shared__ uint32_t s_mine;
    __shared__ int      s_ok;
    if (tid == 0) {
        s_mine = ((volatile uint32_t *) seq)[self_idx * n_max + r] + 1;
        s_ok   = 1;
    }
    __syncthreads();
    const uint32_t mine   = s_mine;
    const int      parity = (int) (mine & 1);

    const float * src_row = self + (size_t) row * n_embd;
    if constexpr (use_fp16) {
        half * my_pay = (half *) pay_raw + ((size_t) (self_idx * 2 + parity) * n_max + r) * n_embd;
        const int n8 = n_embd / 8;
        for (int j = tid; j < n8; j += blockDim.x) {
            const float4 a = ((const float4 *) src_row)[j * 2 + 0];
            const float4 b = ((const float4 *) src_row)[j * 2 + 1];
            half2 h0 = __floats2half2_rn(a.x, a.y);
            half2 h1 = __floats2half2_rn(a.z, a.w);
            half2 h2 = __floats2half2_rn(b.x, b.y);
            half2 h3 = __floats2half2_rn(b.z, b.w);
            uint4 pack;
            pack.x = *(uint32_t *) &h0;
            pack.y = *(uint32_t *) &h1;
            pack.z = *(uint32_t *) &h2;
            pack.w = *(uint32_t *) &h3;
            ((uint4 *) my_pay)[j] = pack;
        }
    } else {
        float * my_pay = (float *) pay_raw + ((size_t) (self_idx * 2 + parity) * n_max + r) * n_embd;
        const int n4 = n_embd / 4;
        for (int j = tid; j < n4; j += blockDim.x) {
            ((float4 *) my_pay)[j] = ((const float4 *) src_row)[j];
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
#if defined(GGML_USE_HIP)
        __hip_atomic_store(&seq[self_idx * n_max + r], mine, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        ((volatile uint32_t *) seq)[self_idx * n_max + r] = mine;
        __threadfence_system();
#endif
        if constexpr (record_time) {
            if (r == 0) {
                t_after_write = tp_gpu_clock();
            }
        }
        uint32_t * peer_seq_p = &seq[(1 - self_idx) * n_max + r];
        const uint64_t t0 = tp_gpu_clock();
        uint32_t peer = 0;
        while (true) {
#if defined(GGML_USE_HIP)
            peer = __hip_atomic_load(peer_seq_p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
            peer = *(volatile uint32_t *) peer_seq_p;
#endif
            if ((int32_t) (peer - mine) >= 0) {
                break;
            }
            const uint64_t now_t = tp_gpu_clock();
            if (now_t > t0 && (now_t - t0) > wait_ticks) {
                s_ok = 0;
                if (atomicCAS(&hdr->err, 0u, 1u) == 0u) {
                    hdr->rank = self_idx;
                    hdr->row  = row;
                    hdr->mine = mine;
                    hdr->peer = peer;
                    __threadfence_system();
                }
                break;
            }
#if defined(GGML_USE_HIP)
            __builtin_amdgcn_s_sleep(1);
#endif
        }
        __threadfence_system();
        if constexpr (record_time) {
            if (r == 0) {
                t_after_spin = tp_gpu_clock();
            }
        }
    }
    __syncthreads();

    float * out_row = dst + (size_t) row * n_embd;
    const int ok = s_ok;
    if constexpr (use_fp16) {
        const half * peer_pay = (const half *) pay_raw + ((size_t) ((1 - self_idx) * 2 + parity) * n_max + r) * n_embd;
        const int n8 = n_embd / 8;
        for (int j = tid; j < n8; j += blockDim.x) {
            float4 a = ((const float4 *) src_row)[j * 2 + 0];
            float4 b = ((const float4 *) src_row)[j * 2 + 1];
            if (ok) {
#if defined(GGML_USE_HIP)
                const tp_u32x4 v = __builtin_nontemporal_load(((const tp_u32x4 *) peer_pay) + j);
                uint4 pack = {v[0], v[1], v[2], v[3]};
#else
                const uint4 pack = ((const uint4 *) peer_pay)[j];
#endif
                half2 h0, h1, h2, h3;
                *(uint32_t *) &h0 = pack.x;
                *(uint32_t *) &h1 = pack.y;
                *(uint32_t *) &h2 = pack.z;
                *(uint32_t *) &h3 = pack.w;
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                const float2 f2 = __half22float2(h2);
                const float2 f3 = __half22float2(h3);
                a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
                b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
            }
            ((float4 *) out_row)[j * 2 + 0] = a;
            ((float4 *) out_row)[j * 2 + 1] = b;
        }
    } else {
        const float * peer_pay = (const float *) pay_raw + ((size_t) ((1 - self_idx) * 2 + parity) * n_max + r) * n_embd;
        const int n4 = n_embd / 4;
        for (int j = tid; j < n4; j += blockDim.x) {
#if defined(GGML_USE_HIP)
            tp_f32x4 a = ((const tp_f32x4 *) src_row)[j];
            if (ok) {
                a += __builtin_nontemporal_load(((const tp_f32x4 *) peer_pay) + j);
            }
            ((tp_f32x4 *) out_row)[j] = a;
#else
            float4 a = ((const float4 *) src_row)[j];
            if (ok) {
                const float4 b = ((const float4 *) peer_pay)[j];
                a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
            }
            ((float4 *) out_row)[j] = a;
#endif
        }
    }
    if constexpr (record_time) {
        __syncthreads();
        if (tid == 0 && r == 0) {
            const uint64_t t_end = tp_gpu_clock();
            atomicAdd(&hdr->spin_write_ticks[self_idx], (unsigned long long) (t_after_write - t_start));
            atomicAdd(&hdr->spin_wait_ticks[self_idx],  (unsigned long long) (t_after_spin  - t_after_write));
            atomicAdd(&hdr->spin_add_ticks[self_idx],   (unsigned long long) (t_end         - t_after_spin));
            atomicAdd(&hdr->spin_total_ticks[self_idx], (unsigned long long) (t_end         - t_start));
            atomicAdd(&hdr->spin_count[self_idx],       1ull);
        }
    }
}

void ggml_cuda_op_tp_add_peer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * self = dst->src[0];

    const int32_t self_idx = ggml_get_op_params_i32(dst, 0);
    const int n_embd   = (int) self->ne[0];
    const int n_tokens = (int) ggml_nrows(self);

    GGML_ASSERT(self->type == GGML_TYPE_F32 && ggml_is_contiguous(self));
    GGML_ASSERT(self_idx == 0 || self_idx == 1);
    GGML_ASSERT(g_tp_mem && "ggml_backend_cuda_tp_init was not called");
    GGML_ASSERT(n_embd == g_tp_n_embd);
    GGML_ASSERT(n_embd % 8 == 0);

    if (n_tokens == 0 || n_embd == 0) {
        return;
    }

    const float * self_d = (const float *) self->data;
    float       * dst_d  = (float *) dst->data;
    uint32_t    * seq    = tp_seq_ptr();
    void        * pay    = (void *) tp_pay_ptr();
    tp_hdr      * hdr    = tp_hdr_ptr();

    static const bool fp16_all   = getenv("GGML_TP_FP16") && atoi(getenv("GGML_TP_FP16")) != 0;
    static const bool fp16_pre   = !getenv("GGML_TP_PREFILL_FP16") || atoi(getenv("GGML_TP_PREFILL_FP16")) != 0;
    const bool use_fp16          = fp16_all || (fp16_pre && n_tokens > 32);
    static const bool force_spin = getenv("GGML_TP_FORCE_SPIN") && atoi(getenv("GGML_TP_FORCE_SPIN")) != 0;
    const bool time_on           = tp_time_enabled();
    const uint64_t timeout_ms    = tp_timeout_ms();

    bool is_capturing = false;
#if defined(GGML_USE_HIP)
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(ctx.stream(), &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone) {
        is_capturing = true;
    }
#else
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(ctx.stream(), &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
        is_capturing = true;
    }
#endif

    // Capture path (or GGML_TP_FORCE_SPIN=1 for small decode batches): single fused GPU-spin kernel.
    // All Tensile/rocBLAS modules were pre-loaded during the eager warmup pass.
    if ((is_capturing || force_spin) && n_tokens <= 32 && n_tokens <= (int) g_tp_n_max) {
        const int block = use_fp16 ? std::min(n_embd / 8, 256) : std::min(n_embd / 4, 256);
#if defined(GGML_USE_HIP)
        // 100 MHz clock on gfx1100; cap spin wait at min(timeout_ms, 15000 ms) so hangs abort cleanly
        const uint64_t wait_ticks = std::min<uint64_t>(timeout_ms, 15000ull) * 100000ull;
#else
        const uint64_t wait_ticks = std::min<uint64_t>(timeout_ms, 15000ull) * 1000000ull;
#endif
        if (use_fp16) {
            if (time_on) {
                tp_exchange_spin_kernel<true, true><<<n_tokens, block, 0, ctx.stream()>>>(
                    self_d, dst_d, seq, pay, hdr, n_embd, (int) g_tp_n_max, 0, self_idx, wait_ticks);
            } else {
                tp_exchange_spin_kernel<true, false><<<n_tokens, block, 0, ctx.stream()>>>(
                    self_d, dst_d, seq, pay, hdr, n_embd, (int) g_tp_n_max, 0, self_idx, wait_ticks);
            }
        } else {
            if (time_on) {
                tp_exchange_spin_kernel<false, true><<<n_tokens, block, 0, ctx.stream()>>>(
                    self_d, dst_d, seq, pay, hdr, n_embd, (int) g_tp_n_max, 0, self_idx, wait_ticks);
            } else {
                tp_exchange_spin_kernel<false, false><<<n_tokens, block, 0, ctx.stream()>>>(
                    self_d, dst_d, seq, pay, hdr, n_embd, (int) g_tp_n_max, 0, self_idx, wait_ticks);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Fast hardware-SDMA double-buffered path for large ring-prefill exchanges (n_tokens > 1024).
    // Hosted MoE only runs for n_tokens <= ~819 (rows <= 8191): keeping SDMA strictly above 1024
    // guarantees zero ROCr SDMA-ring ABBA deadlock with moe_cache_worker's H2D fill stream while
    // keeping both ranks 100% lockstep on the exact same exchange path.
    static const bool sdma_on = !getenv("GGML_TP_PREFILL_SDMA") || atoi(getenv("GGML_TP_PREFILL_SDMA")) != 0;
    static const int sdma_min_tok = getenv("GGML_TP_SDMA_MIN_TOK") ? atoi(getenv("GGML_TP_SDMA_MIN_TOK")) : 1024;
    if (sdma_on && n_tokens > sdma_min_tok && !is_capturing) {
        bool sdma_ok = false;
        {
            std::lock_guard<std::mutex> lk(g_tp_mu);
            sdma_ok = tp_eager_ensure_locked(ctx.device, self_idx, use_fp16);
        }
        if (sdma_ok) {
            const int block = use_fp16 ? std::min(n_embd / 8, 256) : std::min(n_embd / 4, 256);
            struct tp_sdma_acc {
                hipEvent_t pub0 = nullptr, pub1 = nullptr, add0 = nullptr, add1 = nullptr;
                bool add_pending = false;
                double pub_us = 0, add_us = 0, wait_us = 0;
                int n = 0;
            };
            static tp_sdma_acc sacc[2];
            tp_sdma_acc * ta = time_on ? &sacc[self_idx] : nullptr;
            if (ta && !ta->pub0) {
                CUDA_CHECK(hipEventCreate(&ta->pub0));
                CUDA_CHECK(hipEventCreate(&ta->pub1));
                CUDA_CHECK(hipEventCreate(&ta->add0));
                CUDA_CHECK(hipEventCreate(&ta->add1));
            }
            static const int eager_stride = getenv("GGML_TP_TIME_N") ? std::max(1, atoi(getenv("GGML_TP_TIME_N"))) : 96;
            for (int row0 = 0; row0 < n_tokens; row0 += (int) g_tp_n_max) {
                const int rows = std::min((int) g_tp_n_max, n_tokens - row0);
                const uint64_t mine = ++g_tp_eager_local[self_idx];
                const int parity = (int) (mine & 1ull);
                if (ta) { CUDA_CHECK(hipEventRecord(ta->pub0, ctx.stream())); }
                if (use_fp16) {
                    tp_f32_to_f16_kernel<<<rows, std::min(n_embd / 8, 256), 0, ctx.stream()>>>(
                        self_d + (size_t) row0 * n_embd, g_tp_eager_f16[self_idx], n_embd);
                    CUDA_CHECK(cudaMemcpyAsync(g_tp_eager_pay[self_idx][parity], g_tp_eager_f16[self_idx],
                        (size_t) rows * n_embd * sizeof(half), cudaMemcpyDeviceToHost, ctx.stream()));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(g_tp_eager_pay[self_idx][parity], self_d + (size_t) row0 * n_embd,
                        (size_t) rows * n_embd * sizeof(float), cudaMemcpyDeviceToHost, ctx.stream()));
                }
                if (ta) { CUDA_CHECK(hipEventRecord(ta->pub1, ctx.stream())); }
                if (!ggml_cuda_moe_hosted_wait((void *) ctx.stream(), nullptr, ctx.device)) {
                    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
                }
                if (ta) {
                    float ms = 0;
                    CUDA_CHECK(hipEventElapsedTime(&ms, ta->pub0, ta->pub1));
                    ta->pub_us += (double) ms * 1000.0;
                    if (ta->add_pending) {
                        CUDA_CHECK(hipEventElapsedTime(&ms, ta->add0, ta->add1));
                        ta->add_us += (double) ms * 1000.0;
                        ta->add_pending = false;
                    }
                }
                g_tp_eager_seq[self_idx].store(mine, std::memory_order_release);
                const uint64_t t0 = tp_now_ms();
                uint64_t wait_t0_us = 0;
                if (ta) {
                    timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
                    wait_t0_us = (uint64_t) ts.tv_sec * 1000000ull + (uint64_t) ts.tv_nsec / 1000ull;
                }
                bool ok = true;
                while (g_tp_eager_seq[1 - self_idx].load(std::memory_order_acquire) < mine) {
                    if (tp_now_ms() - t0 > timeout_ms) {
                        ok = false;
                        tp_hdr * h = tp_hdr_ptr();
                        if (__sync_bool_compare_and_swap(&h->err, 0u, 1u)) {
                            h->rank = self_idx; h->row = row0;
                            h->mine = (uint32_t) mine;
                            h->peer = (uint32_t) g_tp_eager_seq[1 - self_idx].load(std::memory_order_relaxed);
                        }
                        break;
                    }
#if defined(__x86_64__)
                    __builtin_ia32_pause();
#endif
                }
                if (ta) { CUDA_CHECK(hipEventRecord(ta->add0, ctx.stream())); }
                if (use_fp16) {
                    tp_eager_add_kernel<true><<<rows, block, 0, ctx.stream()>>>(
                        self_d, dst_d, g_tp_eager_dev[1 - self_idx][parity], n_embd, row0, ok ? 1 : 0);
                } else {
                    tp_eager_add_kernel<false><<<rows, block, 0, ctx.stream()>>>(
                        self_d, dst_d, g_tp_eager_dev[1 - self_idx][parity], n_embd, row0, ok ? 1 : 0);
                }
                CUDA_CHECK(cudaGetLastError());
                if (ta) {
                    CUDA_CHECK(hipEventRecord(ta->add1, ctx.stream()));
                    ta->add_pending = true;
                    timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
                    const uint64_t now_us = (uint64_t) ts.tv_sec * 1000000ull + (uint64_t) ts.tv_nsec / 1000ull;
                    ta->wait_us += (double) now_us - (double) wait_t0_us;
                    ta->n += 1;
                    if (ta->n % eager_stride == 0) {
                        const double inv = 1.0 / (double) eager_stride;
                        fprintf(stderr, "tp sdma: rank %d  publish %.2f us, peer wait %.2f us, add %.2f us\n",
                                self_idx, ta->pub_us * inv, ta->wait_us * inv, ta->add_us * inv);
                        ta->pub_us = ta->add_us = ta->wait_us = 0;
                    }
                }
            }
            return;
        }
    }

    // Eager / prefill fallback: deadlock-safe publish + host wait + add (vectorized 16B transfers).
    const int block = use_fp16 ? std::min(n_embd / 8, 256) : std::min(n_embd / 4, 256);
    struct tp_time_acc {
        hipEvent_t pub0 = nullptr, pub1 = nullptr, add0 = nullptr, add1 = nullptr;
        bool add_pending = false;
        double pub_us = 0, add_us = 0, wait_us = 0;
        int n = 0;
    };
    static tp_time_acc acc[2];
    tp_time_acc * ta = time_on ? &acc[self_idx] : nullptr;
    if (ta && !ta->pub0) {
        CUDA_CHECK(hipEventCreate(&ta->pub0));
        CUDA_CHECK(hipEventCreate(&ta->pub1));
        CUDA_CHECK(hipEventCreate(&ta->add0));
        CUDA_CHECK(hipEventCreate(&ta->add1));
    }
    static const int eager_stride = getenv("GGML_TP_TIME_N") ? std::max(1, atoi(getenv("GGML_TP_TIME_N"))) : 96;

    for (int row0 = 0; row0 < n_tokens; row0 += (int) g_tp_n_max) {
        const int rows = std::min((int) g_tp_n_max, n_tokens - row0);
        if (ta) {
            CUDA_CHECK(hipEventRecord(ta->pub0, ctx.stream()));
        }
        if (use_fp16) {
            tp_publish_kernel<true><<<rows, block, 0, ctx.stream()>>>(self_d, seq, pay, n_embd, (int) g_tp_n_max, row0, self_idx);
        } else {
            tp_publish_kernel<false><<<rows, block, 0, ctx.stream()>>>(self_d, seq, pay, n_embd, (int) g_tp_n_max, row0, self_idx);
        }
        CUDA_CHECK(cudaGetLastError());
        if (ta) {
            CUDA_CHECK(hipEventRecord(ta->pub1, ctx.stream()));
        }
        if (!ggml_cuda_moe_hosted_wait((void *) ctx.stream(), nullptr, ctx.device)) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        }
        if (ta) {
            float ms = 0;
            CUDA_CHECK(hipEventElapsedTime(&ms, ta->pub0, ta->pub1));
            ta->pub_us += (double) ms * 1000.0;
            if (ta->add_pending) {
                CUDA_CHECK(hipEventElapsedTime(&ms, ta->add0, ta->add1));
                ta->add_us += (double) ms * 1000.0;
                ta->add_pending = false;
            }
        }

        const uint64_t t0 = tp_now_ms();
        uint64_t wait_t0_us = 0;
        if (ta) {
            timespec ts;
            clock_gettime(CLOCK_MONOTONIC, &ts);
            wait_t0_us = (uint64_t) ts.tv_sec * 1000000ull + (uint64_t) ts.tv_nsec / 1000ull;
        }
        int bad = -1;
        uint32_t bad_mine = 0, bad_peer = 0;
        for (int r = 0; r < rows; ++r) {
            const uint32_t mine = ((volatile uint32_t *) seq)[self_idx * (int) g_tp_n_max + r];
            uint32_t peer = __atomic_load_n(&seq[(1 - self_idx) * (int) g_tp_n_max + r], __ATOMIC_ACQUIRE);
            while ((int32_t) (peer - mine) < 0) {
                if (tp_now_ms() - t0 > timeout_ms) {
                    bad = row0 + r;
                    bad_mine = mine;
                    bad_peer = peer;
                    break;
                }
                peer = __atomic_load_n(&seq[(1 - self_idx) * (int) g_tp_n_max + r], __ATOMIC_ACQUIRE);
            }
            if (bad >= 0) {
                break;
            }
        }
        if (bad >= 0) {
            tp_hdr * h = tp_hdr_ptr();
            if (__sync_bool_compare_and_swap(&h->err, 0u, 1u)) {
                h->rank = self_idx;
                h->row  = bad;
                h->mine = bad_mine;
                h->peer = bad_peer;
            }
        }
        if (ta) {
            CUDA_CHECK(hipEventRecord(ta->add0, ctx.stream()));
        }
        if (use_fp16) {
            tp_add_kernel<true><<<rows, block, 0, ctx.stream()>>>(self_d, dst_d, seq, pay, n_embd, (int) g_tp_n_max, row0, self_idx, bad < 0);
        } else {
            tp_add_kernel<false><<<rows, block, 0, ctx.stream()>>>(self_d, dst_d, seq, pay, n_embd, (int) g_tp_n_max, row0, self_idx, bad < 0);
        }
        CUDA_CHECK(cudaGetLastError());
        if (ta) {
            CUDA_CHECK(hipEventRecord(ta->add1, ctx.stream()));
            ta->add_pending = true;
            timespec ts;
            clock_gettime(CLOCK_MONOTONIC, &ts);
            const uint64_t now_us = (uint64_t) ts.tv_sec * 1000000ull + (uint64_t) ts.tv_nsec / 1000ull;
            ta->wait_us += (double) now_us - (double) wait_t0_us;
            ta->n += 1;
            if (ta->n % eager_stride == 0) {
                const double inv = 1.0 / (double) eager_stride;
                fprintf(stderr, "tp eager: rank %d  per exchange publish %.2f us, peer wait %.2f us, add %.2f us\n",
                        self_idx, ta->pub_us * inv, ta->wait_us * inv, ta->add_us * inv);
                ta->pub_us = ta->add_us = ta->wait_us = 0;
            }
        }
    }
}
