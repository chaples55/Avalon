#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#ifdef GGML_USE_HIP
#define GGML_CUDA_NAME "ROCm"
#define GGML_CUBLAS_NAME "hipBLAS"
#elif defined(GGML_USE_MUSA)
#define GGML_CUDA_NAME "MUSA"
#define GGML_CUBLAS_NAME "muBLAS"
#else
#define GGML_CUDA_NAME "CUDA"
#define GGML_CUBLAS_NAME "cuBLAS"
#endif
#define GGML_CUDA_MAX_DEVICES       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_cuda_init(int device);

GGML_BACKEND_API bool ggml_backend_is_cuda(ggml_backend_t backend);

// device buffer
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device);

// Compute buffers taken from the MoE cache of this device while it is idle (prefill).
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_borrowed_buffer_type(int device, void * session, ggml_backend_t backend);
// session and backend a borrowed buffer type takes its memory from; false for any other type
GGML_BACKEND_API bool ggml_backend_cuda_borrowed_buffer_type_source(ggml_backend_buffer_type_t buft, void ** session, ggml_backend_t * backend);

// conduct allreduce operation between devices
GGML_BACKEND_API bool ggml_backend_cuda_allreduce_tensor(ggml_backend_t * backends, struct ggml_tensor ** tensors, size_t n_backends);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void);

GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);
GGML_BACKEND_API void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size);
GGML_BACKEND_API void ggml_backend_cuda_unregister_host_buffer(void * buffer);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cuda_reg(void);

#ifdef  __cplusplus
}
#endif
#ifdef __cplusplus
extern "C" {
#endif
GGML_API void * ggml_cuda_host_alloc_mapped(size_t size);
// tensor-parallel exchange memory (GGML_OP_TP_ADD_PEER): pinned, mapped, coherent host memory shared by every device of
// the process. init once before the first graph that exchanges; reset only while no exchange runs; check after a sync
GGML_BACKEND_API bool     ggml_backend_cuda_tp_init(int64_t n_embd, int64_t n_max);
GGML_BACKEND_API void     ggml_backend_cuda_tp_reset(void);
GGML_BACKEND_API bool     ggml_backend_cuda_tp_check(char * msg, size_t n);
GGML_BACKEND_API uint32_t ggml_backend_cuda_tp_seq(int rank, int row);
GGML_BACKEND_API void     ggml_backend_cuda_h2d_batch_begin(void);
GGML_BACKEND_API void     ggml_backend_cuda_h2d_batch_end(void);
#ifdef __cplusplus
}
#endif
