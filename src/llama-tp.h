#pragma once

// tensor-parallel decode (plan T2): rank-local geometry, weight slicing at load
// (TP-DESIGN.md: two-model design, slice-at-load, gather for multi-segment families)

#include <string>
#include <vector>

struct llama_hparams;
struct llama_model_loader;

// localizes hparams to one rank (halves the split dims) - call right after load_arch_hparams
bool llama_tp_localize_hparams(llama_hparams & hp, int rank, int nranks, std::string & err);

// transforms ml.weights so the whole load pipeline sees rank-local tensors: contiguous
// families are re-pointed at their slice in the file, the rest get a gather plan (applied
// by llama_tp_gather after load_all_data)
bool llama_tp_transform_weights(llama_model_loader & ml, int rank, int nranks,
                                const llama_hparams & hp, std::string & err);

// loads the multi-segment / column-sliced tensors correctly: reads the full bytes from the
// file and scatters them into the slice-shaped tensor buffers. no-op if all families were
// contiguous. call right after load_all_data
void llama_tp_gather(llama_model_loader & ml, std::string & err);
