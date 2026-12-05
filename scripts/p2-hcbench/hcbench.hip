// HC K2/K3 microbench (plan 2P.5): the production shapes, weights rotated over NCOPY copies (> L2 + Infinity Cache)
// build: hipcc -O3 --offload-arch=gfx1100 hcbench.hip -o hcbench
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>
#include <cmath>

#define WARP_SIZE 32
#define QK8_0 32
#define QK8_1 32
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

struct block_q8_0 { half d; int8_t qs[QK8_0]; };
struct block_q8_1 { half2 ds; int8_t qs[QK8_1]; };
static_assert(sizeof(block_q8_0) == 34, "");
static_assert(sizeof(block_q8_1) == 36, "");

static __device__ __forceinline__ int dp4a(int a, int b, int c) { return __builtin_amdgcn_sudot4(true, a, true, b, c, false); }
static __device__ __forceinline__ int get_int_b2(const void * x, int i) {
    const uint16_t * x16 = (const uint16_t *) x;
    return x16[2*i] | (x16[2*i + 1] << 16);
}
template <int W = WARP_SIZE> static __device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = W/2; o > 0; o >>= 1) v += __shfl_xor(v, o, WARP_SIZE);
    return v;
}
template <int W = WARP_SIZE> static __device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = W/2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, WARP_SIZE));
    return v;
}

static float bench(const char * name, int iters, void (*launch)(int, hipStream_t), hipStream_t s, double bytes) {
    for (int i = 0; i < 3000; ++i) launch(i, s);
    CK(hipGetLastError());
    CK(hipStreamSynchronize(s));
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    CK(hipEventRecord(a, s));
    for (int i = 0; i < iters; ++i) launch(i, s);
    CK(hipEventRecord(b, s)); CK(hipEventSynchronize(b));
    float ms; CK(hipEventElapsedTime(&ms, a, b));
    const float us = ms * 1000.0f / iters;
    printf("%-28s %7.2f us  %6.0f GB/s\n", name, us, bytes / (us * 1e3));
    return us;
}

#include "hcbench_kernels.inc"

int main(int argc, char ** argv) {
    g_T = argc > 1 ? atoi(argv[1]) : 5;
    setup();
    hipStream_t s; CK(hipStreamCreate(&s));
    run_all(s);
    check();
    return 0;
}
