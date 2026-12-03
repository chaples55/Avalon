#include "tp-add-peer.cuh"

#include <cstdio>

struct tp_slot_row {
    float seq;
    float v[1];
};

__global__ void tp_add_peer_kernel(
        const float * __restrict__ self,
        float       * __restrict__ dst,
        volatile float * slots,
        const int n_embd,
        const int stride,     // n_embd + 1
        const int n_max,      // rows per rank-parity half
        const int self_idx) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    // seq lives per (rank, row); payloads are parity double-buffered so a rank that
    // runs ahead cannot overwrite the payload the lagging peer's current kernel is
    // about to read: kernel k uses buffer k%2, and a rank may only reach k+2 after
    // the peer started k+1, i.e. after the peer finished reading buffer k%2 at k
    const long seq_base = ((long) self_idx * n_max + row) * stride;
    const float mine = slots[seq_base] + 1.0f;
    const int parity = ((int) mine) % 2;
    const long my_pay   = (((long) self_idx * 2 + parity) * n_max + row) * stride + 1;
    const long peer_seq = ((long) (1 - self_idx) * n_max + row) * stride;
    const long peer_pay = (((long) (1 - self_idx) * 2 + parity) * n_max + row) * stride + 1;

    for (int j = tid; j < n_embd; j += blockDim.x) {
        slots[my_pay + j] = self[row * n_embd + j];
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        slots[seq_base] = mine;
        // time-based cap: a volatile host read is a PCIe round-trip (~us), so counting
        // iterations gives a ~5-10 s worst case per kernel - unusable. clock64() runs at
        // roughly 1 GHz on RDNA10/11: 50000 ticks ~= 50 ms gives real lockstep ample
        // time (the peer's wait is microseconds) while warmup graphs give up promptly
        unsigned long long t0 = clock64();
        while (slots[peer_seq] < mine && (clock64() - t0) < 200000000ULL) { }
    }
    __syncthreads();
    __threadfence_system();
    for (int j = tid; j < n_embd; j += blockDim.x) {
        dst[row * n_embd + j] = self[row * n_embd + j] + slots[peer_pay + j];
    }
}

void ggml_cuda_op_tp_add_peer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * self  = dst->src[0];
    const ggml_tensor * slots = dst->src[1];

    const int32_t self_idx = (int32_t) ggml_get_op_params_i32(dst, 0);
    const int n_embd  = (int) self->ne[0];
    const int n_tokens = (int) self->ne[1];
    const int n_max   = (int) (slots->ne[1] / 4);
    const int stride  = n_embd + 1;

    GGML_ASSERT(self->type == GGML_TYPE_F32 && ggml_is_contiguous(self));
    GGML_ASSERT(n_tokens <= n_max);

    static int n_printed = 0;
    if (n_printed < 100000) {
        ++n_printed;
        fprintf(stderr, "TPLAUNCH self_idx=%d n_tokens=%d n_embd=%d\n", self_idx, n_tokens, n_embd);
        fflush(stderr);
    }

    const float * self_d  = (const float *) self->data;
    float * dst_d         = (float *) dst->data;
    // mapped coherent host memory: device-visible under unified addressing
    volatile float * slots_h = (volatile float *) slots->data;

    if (n_tokens == 0 || n_embd == 0) {
        // reserve/warmup probes may build empty graphs: nothing to exchange
        return;
    }

    const int block = min(n_embd, 1024);
    dim3 grid(n_tokens);
    tp_add_peer_kernel<<<grid, block, 0, ctx.stream()>>>(self_d, dst_d, slots_h, n_embd, stride, n_max, self_idx);

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: tp_add_peer launch failed: %s (n_embd=%d n_tokens=%d block=%d)\n",
                __FILE__, cudaGetErrorString(err), n_embd, n_tokens, block);
        GGML_ABORT("fatal error");
    }
}
