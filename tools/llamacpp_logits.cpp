// Ground-truth logits from llama.cpp, used to verify tinyllm.
//
// Build (from a llama.cpp checkout that has been built into ./build):
//   g++ -O1 -std=c++17 -Wno-deprecated-declarations -I include -I ggml/include \
//       llamacpp_logits.cpp -L build/bin -lllama -lggml -lggml-base -lggml-cpu \
//       -Wl,-rpath,$PWD/build/bin -o llamacpp_logits
//
// Usage: llamacpp_logits <model.gguf> <comma-separated token ids> <out.json> [n_threads] [n_ctx] [last|step]
// Writes {"tokens": [...], "n_vocab": N, "logits": [[...], ...]} with one row per input token.
// "last": only the final token's row (for very long prompts).
// "step": decode token-by-token (llama.cpp's single-token vec path) instead of one batched
// prompt decode; rows are collected after each step. Comparing batch vs step quantifies
// llama.cpp's own prefill-vs-decode numerical difference.
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s model.gguf ids_csv out.json [n_threads]\n", argv[0]);
        return 2;
    }
    std::vector<llama_token> ids;
    {
        std::stringstream ss(argv[2]);
        std::string item;
        while (std::getline(ss, item, ',')) ids.push_back((llama_token) std::atoi(item.c_str()));
    }
    const int n_threads = argc > 4 ? std::atoi(argv[4]) : 1;
    const int n_ctx = argc > 5 ? std::atoi(argv[5]) : 256;
    const bool last_only = argc > 6 && std::string(argv[6]) == "last";
    const bool step_mode = argc > 6 && std::string(argv[6]) == "step";

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "failed to load model\n"); return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) std::max(n_ctx, (int) ids.size());
    cp.n_batch = cp.n_ctx;
    cp.n_ubatch = 256;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.type_k = GGML_TYPE_F32;  // keep the KV cache in f32 so it matches tinyllm
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "failed to create context\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<std::vector<float>> step_rows;
    if (step_mode) {
        for (size_t i = 0; i < ids.size(); i++) {
            llama_batch b1 = llama_batch_init(1, 0, 1);
            b1.n_tokens = 1;
            b1.token[0] = ids[i];
            b1.pos[0] = (int32_t) i;
            b1.n_seq_id[0] = 1;
            b1.seq_id[0][0] = 0;
            b1.logits[0] = 1;
            int rc = llama_decode(ctx, b1);
            llama_batch_free(b1);
            if (rc != 0) { fprintf(stderr, "step decode failed at %zu\n", i); return 1; }
            const float * lg = llama_get_logits(ctx);
            step_rows.emplace_back(lg, lg + n_vocab);
        }
    } else {
        llama_batch batch = llama_batch_init((int) ids.size(), 0, 1);
        batch.n_tokens = (int) ids.size();
        for (int i = 0; i < batch.n_tokens; i++) {
            batch.token[i] = ids[i];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "llama_decode failed\n"); return 1; }
        llama_batch_free(batch);
    }

    FILE * f = fopen(argv[3], "w");
    fprintf(f, "{\"tokens\": [");
    for (size_t i = 0; i < ids.size(); i++) fprintf(f, "%s%d", i ? ", " : "", ids[i]);
    fprintf(f, "], \"n_vocab\": %d, \"logits\": [", n_vocab);
    bool first_row = true;
    for (size_t i = last_only ? ids.size() - 1 : 0; i < ids.size(); i++) {
        const float * lg = step_mode ? step_rows[i].data() : llama_get_logits_ith(ctx, (int) i);
        fprintf(f, "%s[", first_row ? "" : ", ");
        first_row = false;
        for (int v = 0; v < n_vocab; v++) fprintf(f, "%s%.9g", v ? ", " : "", lg[v]);
        fprintf(f, "]");
    }
    fprintf(f, "]}\n");
    fclose(f);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
