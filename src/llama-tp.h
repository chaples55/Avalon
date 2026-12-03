#pragma once

// tensor-parallel decode (plan T2): post-load slicing of the rank-local weight families
// for qwen4exp (TP-DESIGN.md). The pack loads unmodified; this runs after load_all_data.

#include <string>

struct llama_model_base;
struct llama_model_loader;

// slices the loaded tensors down to `rank` of `nranks` (pointer surgery for contiguous
// row slices, gather into a private buffer for multi-segment and column families) and
// then localizes the model hparams. call right after load_all_data, before ctx creation
bool llama_tp_post_load(llama_model_base & model, llama_model_loader & ml,
                        int rank, int nranks, std::string & err);
