// ggml_tp_add_peer: the tensor-parallel exchange over mapped coherent host memory owned by the backend.
// dst[token, :] = self[token, :] + peer[token, :]; each rank writes its partial, publishes a per-row seq, spins on the
// peer's seq, then reads and adds. Seq parity holds because the engine runs the ranks' ubatches in lockstep.
#pragma once

#include "common.cuh"
#include "ggml-cuda.h"

void ggml_cuda_op_tp_add_peer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
