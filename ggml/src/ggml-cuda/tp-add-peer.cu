#include "tp-add-peer.cuh"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <time.h>
#include <mutex>

// The exchange memory is owned here, not by a graph tensor: a host-buffer source of a CUDA op is copied to the device
// by the scheduler, which gave each rank a private copy and no exchange at all. Layout (one allocation, pinned,
// mapped and coherent, so a kernel spinning on one card sees the other card's stores without a stream sync):
//   hdr  : tp_hdr (error report)
//   seq  : uint32 [2 ranks][n_max rows]
//   pay  : float  [2 ranks][2 parities][n_max rows][n_embd]
struct tp_hdr {
    uint32_t err;          // 0 = fine; 1 = a wait ran out of time
    int32_t  rank;
    int32_t  row;
    uint32_t mine;
    uint32_t peer;
    uint32_t pad[11];
};

static std::mutex  g_tp_mu;
static void      * g_tp_mem    = nullptr;
static size_t      g_tp_bytes  = 0;
static int64_t     g_tp_n_embd = 0;
static int64_t     g_tp_n_max  = 0;

static tp_hdr   * tp_hdr_ptr() { return (tp_hdr *) g_tp_mem; }
static uint32_t * tp_seq_ptr() { return (uint32_t *) ((char *) g_tp_mem + sizeof(tp_hdr)); }
static float    * tp_pay_ptr() { return (float *) ((char *) g_tp_mem + sizeof(tp_hdr) + 2 * g_tp_n_max * sizeof(uint32_t)); }

bool ggml_backend_cuda_tp_init(int64_t n_embd, int64_t n_max) {
    std::lock_guard<std::mutex> lk(g_tp_mu);
    if (g_tp_mem) {
        return g_tp_n_embd == n_embd && g_tp_n_max == n_max;
    }
    const size_t bytes = sizeof(tp_hdr) + 2 * n_max * sizeof(uint32_t) + 4 * n_max * n_embd * sizeof(float);
    void * mem = nullptr;
#if defined(GGML_USE_HIP)
    const hipError_t err = hipHostMalloc(&mem, bytes, hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable);
    if (err != hipSuccess) {
        fprintf(stderr, "%s: hipHostMalloc(%zu) failed: %s\n", __func__, bytes, hipGetErrorString(err));
        (void) hipGetLastError();
        return false;
    }
#else
    const cudaError_t err = cudaHostAlloc(&mem, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: cudaHostAlloc(%zu) failed: %s\n", __func__, bytes, cudaGetErrorString(err));
        (void) cudaGetLastError();
        return false;
    }
#endif
    memset(mem, 0, bytes);
    g_tp_mem    = mem;
    g_tp_bytes  = bytes;
    g_tp_n_embd = n_embd;
    g_tp_n_max  = n_max;
    return true;
}

void ggml_backend_cuda_tp_reset(void) {
    std::lock_guard<std::mutex> lk(g_tp_mu);
    if (g_tp_mem) {
        memset(g_tp_mem, 0, sizeof(tp_hdr) + 2 * g_tp_n_max * sizeof(uint32_t));
    }
}

bool ggml_backend_cuda_tp_check(char * msg, size_t n) {
    if (!g_tp_mem) {
        return true;
    }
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

// The wait used to spin inside the kernel. That holds the GPU, and ROCm loads the next Tensile
// code object by blitting onto that same GPU, so the blit never finishes and the other rank
// blocks on the loader lock. Publish, wait on the host, then add.
//
// Parity: kernel k writes parity k % 2. The peer reuses that parity only at k + 2, which it
// starts after it has observed our k + 1, and we publish k + 1 only in the next exchange,
// which is queued behind the add on this stream.

static uint64_t tp_now_ms() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000ull + (uint64_t) ts.tv_nsec / 1000000ull;
}

static uint64_t tp_timeout_ms() {
    const char * env = getenv("GGML_TP_TIMEOUT_MS");
    // a hang detector, not a pacing limit: during a prompt the peer may legitimately be busy
    // for seconds (rank 0 computes the routed experts the cache lacks on the CPU)
    return env ? (uint64_t) atoll(env) : 120000ull;
}

static __global__ void tp_publish_kernel(
        const float * __restrict__ self,
        volatile uint32_t * seq,
        volatile float    * pay,
        const int n_embd,
        const int n_max,
        const int row0,
        const int self_idx) {
    const int r   = blockIdx.x;
    const int row = row0 + r;
    const int tid = threadIdx.x;

    __shared__ uint32_t s_mine;
    if (tid == 0) {
        s_mine = seq[self_idx * n_max + r] + 1;
    }
    __syncthreads();
    const uint32_t mine   = s_mine;
    const int      parity = (int) (mine & 1);

    volatile float * my_pay = pay + ((size_t) (self_idx * 2 + parity) * n_max + r) * n_embd;
    for (int j = tid; j < n_embd; j += blockDim.x) {
        my_pay[j] = self[(size_t) row * n_embd + j];
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        seq[self_idx * n_max + r] = mine;
        __threadfence_system();
    }
}

static __global__ void tp_add_kernel(
        const float * __restrict__ self,
        float       * __restrict__ dst,
        const volatile uint32_t * seq,
        const volatile float    * pay,
        const int n_embd,
        const int n_max,
        const int row0,
        const int self_idx,
        const int ok) {
    const int r   = blockIdx.x;
    const int row = row0 + r;
    const int tid = threadIdx.x;
    if (!ok) {
        for (int j = tid; j < n_embd; j += blockDim.x) {
            dst[(size_t) row * n_embd + j] = self[(size_t) row * n_embd + j];
        }
        return;
    }
    const uint32_t mine   = seq[self_idx * n_max + r];
    const int      parity = (int) (mine & 1);
    const volatile float * peer_pay = pay + ((size_t) ((1 - self_idx) * 2 + parity) * n_max + r) * n_embd;
    for (int j = tid; j < n_embd; j += blockDim.x) {
        dst[(size_t) row * n_embd + j] = self[(size_t) row * n_embd + j] + peer_pay[j];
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

    if (n_tokens == 0 || n_embd == 0) {
        return;
    }

    const float * self_d = (const float *) self->data;
    float       * dst_d  = (float *) dst->data;
    uint32_t    * seq    = tp_seq_ptr();
    float       * pay    = tp_pay_ptr();
    const int block = std::min(n_embd, 1024);
    const uint64_t timeout_ms = tp_timeout_ms();
    // GGML_TP_TIME=1: GPU time of the publish and add kernels (events around each, so the layer compute
    // before them is not included) and the host wait for the peer. One line per 96 exchanges, a full step.
    static const bool time_on = getenv("GGML_TP_TIME") && atoi(getenv("GGML_TP_TIME")) != 0;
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
    // a batch larger than the rows the memory holds goes in chunks: both ranks see the same batch, so both chunk it
    // the same way and every chunk is one exchange round of its own
    for (int row0 = 0; row0 < n_tokens; row0 += (int) g_tp_n_max) {
        const int rows = std::min((int) g_tp_n_max, n_tokens - row0);
        if (ta) {
            CUDA_CHECK(hipEventRecord(ta->pub0, ctx.stream()));
        }
        tp_publish_kernel<<<rows, block, 0, ctx.stream()>>>(self_d, seq, pay, n_embd, (int) g_tp_n_max, row0, self_idx);
        CUDA_CHECK(cudaGetLastError());
        if (ta) {
            CUDA_CHECK(hipEventRecord(ta->pub1, ctx.stream()));
        }
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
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
            uint32_t peer = ((volatile uint32_t *) seq)[(1 - self_idx) * (int) g_tp_n_max + r];
            while ((int32_t) (peer - mine) < 0) {
                if (tp_now_ms() - t0 > timeout_ms) {
                    bad = row0 + r;
                    bad_mine = mine;
                    bad_peer = peer;
                    break;
                }
                peer = ((volatile uint32_t *) seq)[(1 - self_idx) * (int) g_tp_n_max + r];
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
        tp_add_kernel<<<rows, block, 0, ctx.stream()>>>(self_d, dst_d, seq, pay, n_embd, (int) g_tp_n_max, row0, self_idx, bad < 0);
        CUDA_CHECK(cudaGetLastError());
        if (ta) {
            CUDA_CHECK(hipEventRecord(ta->add1, ctx.stream()));
            ta->add_pending = true;
            timespec ts;
            clock_gettime(CLOCK_MONOTONIC, &ts);
            const uint64_t now_us = (uint64_t) ts.tv_sec * 1000000ull + (uint64_t) ts.tv_nsec / 1000ull;
            ta->wait_us += (double) now_us - (double) wait_t0_us;
            ta->n += 1;
            if (ta->n % 96 == 0) {
                const double inv = 1.0 / 96.0;
                fprintf(stderr, "tp time: rank %d  per exchange publish %.2f us, peer wait %.2f us, add %.2f us\n",
                        self_idx, ta->pub_us * inv, ta->wait_us * inv, ta->add_us * inv);
                ta->pub_us = ta->add_us = ta->wait_us = 0;
            }
        }
    }
}
