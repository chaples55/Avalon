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
// wraps a rank's partial hidden state with GGML_OP_TP_ADD_PEER when the rank pair is active: every batch exchanges,
// in rounds of up to 1024 rows
struct ggml_tensor * llama_tp_wrap(struct ggml_context * ctx, struct ggml_tensor * cur, int64_t n_tokens);

#ifdef __cplusplus
extern "C" {
#endif
void llama_tp_share_ple_set(void * data, size_t bytes);
void * llama_tp_share_ple_get(size_t bytes);
bool llama_tp_expert_split_on(void);
bool llama_tp_vocab_split_on(void);
bool llama_tp_draft_on(void);
#ifdef __cplusplus
}
#endif


