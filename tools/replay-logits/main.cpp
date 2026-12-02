// llama-replay-logits — teacher-forced logits dumper for replay quality checks.
//
// Decodes a fixed text ONE TOKEN AT A TIME (the hosted-MoE decode path) and prints the
// top-N softmax distribution at every position, so two engine configurations can be
// compared by argmax agreement + mean KL (temperature 0 is not bit-reproducible on this
// engine, and the fork's server exposes neither probables nor logprobs).
// llama-perplexity cannot be used for this: it batches whole contexts and never runs the
// hosted decode path.
//
// Usage: llama-replay-logits -m <model.gguf> -f replay_text.txt --tokens 2048 --top 20 \
//          [usual -c/-ub/-fa/-ctk/-ctv/env knobs] > run.json-lines
// Line format: POS TAB id:prob TAB id:prob ...
#include "arg.h"
#include "common.h"
#include "log.h"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <vector>
#include <algorithm>

int main(int argc, char ** argv) {
    ggml_time_init();

    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_PERPLEXITY)) {
        return 1;
    }
    common_init();

    std::string text;
    {
        std::ifstream f(params.in_file);
        if (!f) {
            fprintf(stderr, "%s: cannot read text file '%s' (use -f)\n", __func__, params.in_file.c_str());
            return 1;
        }
        std::stringstream ss;
        ss << f.rdbuf();
        text = ss.str();
    }

    int n_tokens_max = 2048;
    int top_n = 20;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--tokens") && i + 1 < argc) { n_tokens_max = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--top") && i + 1 < argc) { top_n = atoi(argv[++i]); }
    }

    common_init_resultPtr llama_init = common_init_from_params(params);
    llama_model *   model = llama_init->model.get();
    llama_context * ctx   = llama_init->context.get();
    if (!model || !ctx) {
        fprintf(stderr, "%s: model/context init failed\n", __func__);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> tokens;
    common_tokenize(vocab, text, tokens, /* special */ false);
    if ((int) tokens.size() > n_tokens_max) {
        tokens.resize(n_tokens_max);
    }
    fprintf(stderr, "%s: replaying %zu teacher-forced steps, vocab %d, top %d\n",
            __func__, tokens.size(), n_vocab, top_n);

    llama_batch batch = llama_batch_init(1, 0, 1);
    std::vector<float> probs(n_vocab);

    for (size_t i = 0; i < tokens.size(); ++i) {
        llama_batch_clear(batch);
        llama_batch_add(batch, tokens[i], (llama_pos) i, { 0 }, /* logits */ true);
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "%s: decode failed at step %zu\n", __func__, i);
            return 1;
        }
        const float * logits = llama_get_logits(ctx);
        if (!logits) {
            fprintf(stderr, "%s: no logits at step %zu\n", __func__, i);
            return 1;
        }
        float mx = -1e30f;
        for (int32_t v = 0; v < n_vocab; ++v) { mx = std::max(mx, logits[v]); }
        double sum = 0.0;
        for (int32_t v = 0; v < n_vocab; ++v) { sum += std::exp((double) (logits[v] - mx)); }
        for (int32_t v = 0; v < n_vocab; ++v) { probs[v] = (float) (std::exp((double) (logits[v] - mx)) / sum); }

        std::vector<int32_t> order(n_vocab);
        for (int32_t v = 0; v < n_vocab; ++v) { order[v] = v; }
        std::partial_sort(order.begin(), order.begin() + top_n, order.end(),
                          [&](int32_t a, int32_t b) { return probs[a] > probs[b]; });

        printf("%zu", i);
        for (int k = 0; k < top_n; ++k) {
            printf("\t%d:%.8g", order[k], probs[order[k]]);
        }
        printf("\n");
    }
    fflush(stdout);

    llama_batch_free(batch);
    llama_backend_free();
    return 0;
}
