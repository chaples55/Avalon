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
        const int n_max,
        const int self_idx) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const long my_base  = ((long) self_idx * n_max + row) * stride;
    const long peer_base = ((long) (1 - self_idx) * n_max + row) * stride;

    for (int j = tid; j < n_embd; j += blockDim.x) {
        slots[my_base + 1 + j] = self[row * n_embd + j];
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const float mine = slots[my_base] + 1.0f;
        slots[my_base] = mine;
        // bounded wait: in decode the peer runs in lockstep (wait is microseconds);
        // during graph reserve/warmup the peer may never run this step, so give up
        // after ~25ms and consume whatever the slot holds (garbage, but only warmup)
        long spins = 0;
        while (slots[peer_base] < mine && spins < 5000000L) { ++spins; }
    }
    __syncthreads();
    __threadfence_system();
    for (int j = tid; j < n_embd; j += blockDim.x) {
        dst[row * n_embd + j] = self[row * n_embd + j] + slots[peer_base + 1 + j];
    }
}

void ggml_cuda_op_tp_add_peer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * self  = dst->src[0];
    const ggml_tensor * slots = dst->src[1];

    const int32_t self_idx = (int32_t) ggml_get_op_params_i32(dst, 0);
    const int n_embd  = (int) self->ne[0];
    const int n_tokens = (int) self->ne[1];
    const int n_max   = (int) (slots->ne[1] / 2);
    const int stride  = n_embd + 1;

    GGML_ASSERT(self->type == GGML_TYPE_F32 && ggml_is_contiguous(self));
    GGML_ASSERT(n_tokens <= n_max);

    const float * self_d  = (const float *) self->data;
    float * dst_d         = (float *) dst->data;
    // mapped coherent host memory: device-visible under unified addressing
    volatile float * slots_h = (volatile float *) slots->data;

    const int block = min(n_embd, 1024);
    dim3 grid(n_tokens);
    tp_add_peer_kernel<<<grid, block, 0, ctx.stream()>>>(self_d, dst_d, slots_h, n_embd, stride, n_max, self_idx);

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: tp_add_peer launch failed: %s\n", __FILE__, cudaGetErrorString(err));
        GGML_ABORT("fatal error");
    }
}
