// ggml_tp_add_peer: the tensor-parallel decode exchange over mapped coherent host slots.
// dst[token, :] = self[token, :] + peer[token, :]; each rank writes its partial into its
// slot row, publishes a per-row seq, spins on the peer's seq, then reads and adds.
// Seq parity holds because the engine runs the ranks' ubatches in lockstep.
#pragma once

#include "ggml-cuda/common.cuh"

void ggml_cuda_op_tp_add_peer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
