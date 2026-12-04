#pragma once

#include <functional>
#include <string>
#include <cstddef>
#include <vector>
#include "noMlp/include/noMlp.h"
#include "tokenizer.h"

struct transformerblock
{
    std::vector<float> Wq, Wk, Wv, Wo;
    std::vector<float> rms_gamma1, rms_gamma2;
    std::vector<float2> adam_Wq, adam_Wk, adam_Wv, adam_Wo;
    std::vector<float2> adam_rms_gamma1, adam_rms_gamma2;

    std::string checkpoint_gate, checkpoint_up, checkpoint_down;
    noMlp ffn_gate;
    noMlp ffn_up;
    noMlp ffn_down;

    std::vector<float> cached_x;
    std::vector<float> cached_Q, cached_K, cached_V;
    std::vector<float> cached_scores, cached_lse, cached_results;
    std::vector<float> cached_attn_residual, cached_norm1;
    std::vector<float> cached_gate, cached_up, cached_swiglu;
    std::vector<float> cached_ffn_residual, cached_norm2;
    std::vector<float> cached_rms1_inv, cached_rms2_inv;
    bool last_forward_used_flash = false;
};

struct transformermodel
{
    transformermodel() = default;
    transformermodel(const transformermodel &) = delete;
    transformermodel &operator=(const transformermodel &) = delete;
    transformermodel(transformermodel &&) noexcept = default;
    transformermodel &operator=(transformermodel &&) noexcept = default;

    int vocab_size = 0;
    int dim = 0;
    int numheads = 0;
    int num_layers = 0;
    int max_seq_len = 0;
    int ffn_dim = 0;
    int completed_epochs = 0;
    unsigned long long tokens_seen = 0;
    int adam_step = 1;
    float lr = 0.01f;
    bool use_flash_attention = true;
    bool initialized = false;
    bool last_forward_used_flash = false;

    std::string checkpoint_directory = "checkpoints/default";
    std::vector<float> tokenTable;
    std::vector<float2> adam_tokenTable;
    std::vector<transformerblock> blocks;
    noMlp lm_head; // CUDA projection mirror; its weights are refreshed from tokenTable.
    std::vector<int> cached_tokens;
};

void initilizemodel(transformermodel &m);
void close_model(transformermodel &m);
void update_learning_rate(transformermodel &m, float learning_rate);

void forward(transformermodel &model, const std::vector<int> &tokens,
             std::vector<float> &finalOutput);
void backward(transformermodel &m, const std::vector<int> &targets);

float cross_entropy_loss(const std::vector<float> &probabilities,
                         const std::vector<int> &targets, int vocab_size);
void traingdata(const std::vector<int> &tokens, std::vector<int> &inputs,
                std::vector<int> &targets, int start, int seq_len);
void generate(transformermodel &m, std::vector<int> &tokens, int new_tokens,
              float temperature = 0.0f, int top_k = 0,
              const std::function<bool(int)> &on_token = {});

bool save_model(const std::string &directory, transformermodel &m,
                const MergeRuleMap &mergeRules,
                const std::vector<MergePair> &mergeidx);
bool load_model(const std::string &directory, transformermodel &m,
                MergeRuleMap &mergeRules, std::vector<MergePair> &mergeidx);
bool transformer_math_self_test();
std::size_t parameter_count(const transformermodel &m);
