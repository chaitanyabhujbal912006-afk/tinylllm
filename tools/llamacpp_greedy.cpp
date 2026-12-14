// Greedy (argmax) generation from llama.cpp, used to verify tinyllm's greedy ids.
//
// Build: like llamacpp_logits.cpp (see tools/verify_against_llamacpp.ps1).
//
// Usage: llamacpp_greedy <model.gguf> <comma-separated prompt ids> <n_new> <out.json> [n_threads] [n_ctx] [step]
// Writes {"prompt": [...], "generated": [...]} with exactly n_new generated token ids.
// Argmax ties resolve to the first (smallest) id, matching tinyllm's sampler; EOS is not
// treated specially, so both engines run the identical protocol for comparison.
// "step" feeds the prompt token-by-token (single-token decode path) instead of one batch.
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

static llama_token argmax_first(const float * lg, int n_vocab) {
    int best = 0;
    for (int i = 1; i < n_vocab; i++) {
        if (lg[i] > lg[best]) best = i;
    }
    return best;
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s model.gguf prompt_ids_csv n_new out.json [n_threads] [n_ctx]\n", argv[0]);
        return 2;
    }
    std::vector<llama_token> ids;
    {
        std::stringstream ss(argv[2]);
        std::string item;
        while (std::getline(ss, item, ',')) ids.push_back((llama_token) std::atoi(item.c_str()));
    }
    const int n_new = std::atoi(argv[3]);
    const int n_threads = argc > 5 ? std::atoi(argv[5]) : 1;
    const int n_ctx = argc > 6 ? std::atoi(argv[6]) : 4096;
    const bool step_prompt = argc > 7 && std::string(argv[7]) == "step";

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "failed to load model\n"); return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) std::max(n_ctx, (int) ids.size() + n_new);
    cp.n_batch = cp.n_ctx;
    cp.n_ubatch = 256;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "failed to create context\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    if (step_prompt) {
        for (size_t i = 0; i < ids.size(); i++) {
            llama_batch b1 = llama_batch_init(1, 0, 1);
            b1.n_tokens = 1;
            b1.token[0] = ids[i];
            b1.pos[0] = (int32_t) i;
            b1.n_seq_id[0] = 1;
            b1.seq_id[0][0] = 0;
            b1.logits[0] = (i + 1 == ids.size()) ? 1 : 0;
            int rc = llama_decode(ctx, b1);
            llama_batch_free(b1);
            if (rc != 0) { fprintf(stderr, "step prompt decode failed at %zu\n", i); return 1; }
        }
    } else {
        llama_batch batch = llama_batch_init((int) ids.size(), 0, 1);
        batch.n_tokens = (int) ids.size();
        for (int i = 0; i < batch.n_tokens; i++) {
            batch.token[i] = ids[i];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (i == batch.n_tokens - 1) ? 1 : 0;
        }
        if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "prompt decode failed\n"); return 1; }
        llama_batch_free(batch);
    }

    std::vector<llama_token> generated;
    int pos = (int) ids.size();
    for (int t = 0; t < n_new; t++) {
        const float * lg = llama_get_logits(ctx);
        llama_token next = argmax_first(lg, n_vocab);
        generated.push_back(next);
        if (t + 1 == n_new) break;
        llama_batch b1 = llama_batch_init(1, 0, 1);
        b1.n_tokens = 1;
        b1.token[0] = next;
        b1.pos[0] = pos++;
        b1.n_seq_id[0] = 1;
        b1.seq_id[0][0] = 0;
        b1.logits[0] = 1;
        int rc = llama_decode(ctx, b1);
        llama_batch_free(b1);
        if (rc != 0) { fprintf(stderr, "decode failed at step %d\n", t); return 1; }
    }

    FILE * f = fopen(argv[4], "w");
    fprintf(f, "{\"prompt\": [");
    for (size_t i = 0; i < ids.size(); i++) fprintf(f, "%s%d", i ? ", " : "", ids[i]);
    fprintf(f, "], \"generated\": [");
    for (size_t i = 0; i < generated.size(); i++) fprintf(f, "%s%d", i ? ", " : "", generated[i]);
    fprintf(f, "]}\n");
    fclose(f);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
