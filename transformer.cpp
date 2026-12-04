#include "transformer.h"

#include "flash_attention.cuh"
#include "noMlp/src/adam.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <type_traits>

namespace
{
constexpr float kRmsEpsilon = 1e-5f;
constexpr std::uint32_t kCheckpointVersion = 2;
constexpr char kCheckpointMagic[8] = {'N', 'O', 'G', 'P', 'T', 'M', '1', '\0'};

void require(bool condition, const char *message)
{
    if (!condition)
        throw std::invalid_argument(message);
}

void linear_projection(const std::vector<float> &input,
                       const std::vector<float> &weights,
                       std::vector<float> &output, int rows, int in_dim, int out_dim)
{
    require(rows > 0 && in_dim > 0 && out_dim > 0, "Invalid linear projection shape");
    require(input.size() == static_cast<std::size_t>(rows) * in_dim &&
                weights.size() == static_cast<std::size_t>(in_dim) * out_dim,
            "Linear projection input or weight size mismatch");
    output.assign(static_cast<std::size_t>(rows) * out_dim, 0.0f);
    for (int t = 0; t < rows; ++t)
        for (int k = 0; k < in_dim; ++k)
        {
            const float value = input[static_cast<std::size_t>(t) * in_dim + k];
            for (int j = 0; j < out_dim; ++j)
                output[static_cast<std::size_t>(t) * out_dim + j] +=
                    value * weights[static_cast<std::size_t>(k) * out_dim + j];
        }
}

void linear_projection_backward(const std::vector<float> &input,
                                const std::vector<float> &weights,
                                const std::vector<float> &dy,
                                std::vector<float> &dx,
                                std::vector<float> &dweights,
                                int rows, int in_dim, int out_dim)
{
    require(input.size() == static_cast<std::size_t>(rows) * in_dim &&
                weights.size() == static_cast<std::size_t>(in_dim) * out_dim &&
                dy.size() == static_cast<std::size_t>(rows) * out_dim,
            "Linear projection backward shape mismatch");
    dx.assign(input.size(), 0.0f);
    dweights.assign(weights.size(), 0.0f);
    for (int t = 0; t < rows; ++t)
        for (int k = 0; k < in_dim; ++k)
            for (int j = 0; j < out_dim; ++j)
            {
                const float grad = dy[static_cast<std::size_t>(t) * out_dim + j];
                dweights[static_cast<std::size_t>(k) * out_dim + j] +=
                    input[static_cast<std::size_t>(t) * in_dim + k] * grad;
                dx[static_cast<std::size_t>(t) * in_dim + k] +=
                    weights[static_cast<std::size_t>(k) * out_dim + j] * grad;
            }
}

void apply_rope(std::vector<float> &values, int seq_len, int dim, int numheads)
{
    const int head_dim = dim / numheads;
    for (int t = 0; t < seq_len; ++t)
        for (int h = 0; h < numheads; ++h)
            for (int d = 0; d < head_dim; d += 2)
            {
                const float inv_freq = std::exp(-std::log(10000.0f) * d / head_dim);
                const float angle = static_cast<float>(t) * inv_freq;
                const float cosine = std::cos(angle);
                const float sine = std::sin(angle);
                const std::size_t index = static_cast<std::size_t>(t) * dim + h * head_dim + d;
                const float a = values[index];
                const float b = values[index + 1];
                values[index] = a * cosine - b * sine;
                values[index + 1] = a * sine + b * cosine;
            }
}

void apply_rope_backward(std::vector<float> &gradient, int seq_len, int dim,
                         int numheads)
{
    const int head_dim = dim / numheads;
    for (int t = 0; t < seq_len; ++t)
        for (int h = 0; h < numheads; ++h)
            for (int d = 0; d < head_dim; d += 2)
            {
                const float inv_freq = std::exp(-std::log(10000.0f) * d / head_dim);
                const float angle = static_cast<float>(t) * inv_freq;
                const float cosine = std::cos(angle);
                const float sine = std::sin(angle);
                const std::size_t index = static_cast<std::size_t>(t) * dim + h * head_dim + d;
                const float a = gradient[index];
                const float b = gradient[index + 1];
                gradient[index] = a * cosine + b * sine;
                gradient[index + 1] = -a * sine + b * cosine;
            }
}

void rms_norm(const std::vector<float> &input, const std::vector<float> &gamma,
              std::vector<float> &output, std::vector<float> &inverseRms,
              int rows, int dim)
{
    require(input.size() == static_cast<std::size_t>(rows) * dim &&
                gamma.size() == static_cast<std::size_t>(dim),
            "RMSNorm input or scale size mismatch");
    output.resize(input.size());
    inverseRms.resize(rows);
    for (int t = 0; t < rows; ++t)
    {
        double squareSum = 0.0;
        for (int d = 0; d < dim; ++d)
        {
            const float value = input[static_cast<std::size_t>(t) * dim + d];
            squareSum += static_cast<double>(value) * value;
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(squareSum / dim) + kRmsEpsilon);
        inverseRms[t] = inv;
        for (int d = 0; d < dim; ++d)
        {
            const std::size_t index = static_cast<std::size_t>(t) * dim + d;
            output[index] = input[index] * inv * gamma[d];
        }
    }
}

void rms_norm_backward(const std::vector<float> &input,
                       const std::vector<float> &inverseRms,
                       const std::vector<float> &gamma,
                       const std::vector<float> &dy,
                       std::vector<float> &dx,
                       std::vector<float> &dgamma,
                       int rows, int dim)
{
    require(input.size() == static_cast<std::size_t>(rows) * dim &&
                dy.size() == input.size() && inverseRms.size() == static_cast<std::size_t>(rows) &&
                gamma.size() == static_cast<std::size_t>(dim),
            "RMSNorm backward shape mismatch");
    dx.assign(input.size(), 0.0f);
    dgamma.assign(dim, 0.0f);
    for (int t = 0; t < rows; ++t)
    {
        const float inv = inverseRms[t];
        double dot = 0.0;
        for (int d = 0; d < dim; ++d)
        {
            const std::size_t index = static_cast<std::size_t>(t) * dim + d;
            dgamma[d] += dy[index] * input[index] * inv;
            dot += static_cast<double>(dy[index]) * gamma[d] * input[index];
        }
        const float correction = inv * inv * inv * static_cast<float>(dot / dim);
        for (int d = 0; d < dim; ++d)
        {
            const std::size_t index = static_cast<std::size_t>(t) * dim + d;
            dx[index] = dy[index] * gamma[d] * inv - input[index] * correction;
        }
    }
}

float sigmoid(float value)
{
    if (value >= 0.0f)
        return 1.0f / (1.0f + std::exp(-value));
    const float expValue = std::exp(value);
    return expValue / (1.0f + expValue);
}

float silu(float value)
{
    return value * sigmoid(value);
}

float silu_derivative(float value)
{
    const float s = sigmoid(value);
    return s + value * s * (1.0f - s);
}

bool valid_model_dimensions(int vocab, int dim, int heads, int maxSeq, int ffnDim)
{
    if (vocab < 2 || vocab > 1000000 || dim < 2 || dim > 4096 ||
        heads < 1 || heads > dim || dim % heads != 0 || (dim / heads) % 2 != 0 ||
        maxSeq < 1 || maxSeq > 65536 || ffnDim < 1 || ffnDim > 16384)
        return false;
    const std::size_t vocabSize = static_cast<std::size_t>(vocab);
    const std::size_t modelDim = static_cast<std::size_t>(dim);
    const std::size_t sequence = static_cast<std::size_t>(maxSeq);
    const std::size_t hidden = static_cast<std::size_t>(ffnDim);
    constexpr std::size_t maxKernelIndex = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (vocabSize * modelDim > maxKernelIndex || modelDim * hidden > maxKernelIndex)
        return false;
    const std::size_t largestLayer = std::max({vocabSize, modelDim, hidden});
    if (sequence > maxKernelIndex / largestLayer)
        return false;
    constexpr std::size_t maxReferenceScoreElements = 64u * 1024u * 1024u;
    const std::size_t headCount = static_cast<std::size_t>(heads);
    if (sequence > maxReferenceScoreElements / headCount / sequence)
        return false;
    return true;
}

void attention_reference(const std::vector<float> &q, const std::vector<float> &k,
                         const std::vector<float> &v, std::vector<float> &scores,
                         std::vector<float> &output, int seq_len, int dim, int heads)
{
    const int head_dim = dim / heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    scores.assign(static_cast<std::size_t>(heads) * seq_len * seq_len, 0.0f);
    output.assign(static_cast<std::size_t>(seq_len) * dim, 0.0f);
    for (int h = 0; h < heads; ++h)
        for (int i = 0; i < seq_len; ++i)
        {
            const std::size_t row = (static_cast<std::size_t>(h) * seq_len + i) * seq_len;
            float maxScore = -std::numeric_limits<float>::infinity();
            for (int j = 0; j <= i; ++j)
            {
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d)
                {
                    const std::size_t qi = static_cast<std::size_t>(i) * dim + h * head_dim + d;
                    const std::size_t kj = static_cast<std::size_t>(j) * dim + h * head_dim + d;
                    dot += q[qi] * k[kj];
                }
                scores[row + j] = dot * scale;
                maxScore = std::max(maxScore, scores[row + j]);
            }
            double denominator = 0.0;
            for (int j = 0; j <= i; ++j)
            {
                scores[row + j] = std::exp(scores[row + j] - maxScore);
                denominator += scores[row + j];
            }
            for (int j = 0; j <= i; ++j)
                scores[row + j] /= static_cast<float>(denominator);

            for (int d = 0; d < head_dim; ++d)
            {
                float sum = 0.0f;
                for (int j = 0; j <= i; ++j)
                {
                    const std::size_t vj = static_cast<std::size_t>(j) * dim + h * head_dim + d;
                    sum += scores[row + j] * v[vj];
                }
                output[static_cast<std::size_t>(i) * dim + h * head_dim + d] = sum;
            }
        }
}

void attention_backward_reference(const std::vector<float> &q,
                                  const std::vector<float> &k,
                                  const std::vector<float> &v,
                                  const std::vector<float> &scores,
                                  const std::vector<float> &dy,
                                  std::vector<float> &dq,
                                  std::vector<float> &dk,
                                  std::vector<float> &dv,
                                  int seq_len, int dim, int heads)
{
    const int head_dim = dim / heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    dq.assign(q.size(), 0.0f);
    dk.assign(k.size(), 0.0f);
    dv.assign(v.size(), 0.0f);
    for (int h = 0; h < heads; ++h)
        for (int i = 0; i < seq_len; ++i)
        {
            const std::size_t row = (static_cast<std::size_t>(h) * seq_len + i) * seq_len;
            float softmaxDot = 0.0f;
            std::vector<float> dProbability(i + 1, 0.0f);
            for (int j = 0; j <= i; ++j)
            {
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d)
                {
                    const std::size_t qi = static_cast<std::size_t>(i) * dim + h * head_dim + d;
                    const std::size_t vj = static_cast<std::size_t>(j) * dim + h * head_dim + d;
                    dot += dy[qi] * v[vj];
                    dv[vj] += scores[row + j] * dy[qi];
                }
                dProbability[j] = dot;
                softmaxDot += dot * scores[row + j];
            }
            for (int j = 0; j <= i; ++j)
            {
                const float ds = scores[row + j] * (dProbability[j] - softmaxDot) * scale;
                for (int d = 0; d < head_dim; ++d)
                {
                    const std::size_t qi = static_cast<std::size_t>(i) * dim + h * head_dim + d;
                    const std::size_t kj = static_cast<std::size_t>(j) * dim + h * head_dim + d;
                    dq[qi] += ds * k[kj];
                    dk[kj] += ds * q[qi];
                }
            }
        }
}

void embedding_backward(const std::vector<int> &tokens, const std::vector<float> &dx,
                        std::vector<float> &dTokenTable, int dim, int vocab_size)
{
    dTokenTable.assign(static_cast<std::size_t>(vocab_size) * dim, 0.0f);
    for (std::size_t t = 0; t < tokens.size(); ++t)
        for (int d = 0; d < dim; ++d)
            dTokenTable[static_cast<std::size_t>(tokens[t]) * dim + d] += dx[t * dim + d];
}

void expand_multi_query(const std::vector<float> &input, std::vector<float> &expanded,
                        int rows, int heads, int head_dim)
{
    require(input.size() == static_cast<std::size_t>(rows) * head_dim,
            "Multi-query key/value input shape mismatch");
    expanded.resize(static_cast<std::size_t>(rows) * heads * head_dim);
    for (int row = 0; row < rows; ++row)
        for (int head = 0; head < heads; ++head)
            std::copy_n(input.begin() + static_cast<std::size_t>(row) * head_dim,
                        head_dim,
                        expanded.begin() + (static_cast<std::size_t>(row) * heads + head) * head_dim);
}

void reduce_multi_query(const std::vector<float> &expanded, std::vector<float> &reduced,
                        int rows, int heads, int head_dim)
{
    require(expanded.size() == static_cast<std::size_t>(rows) * heads * head_dim,
            "Multi-query key/value gradient shape mismatch");
    reduced.assign(static_cast<std::size_t>(rows) * head_dim, 0.0f);
    for (int row = 0; row < rows; ++row)
        for (int head = 0; head < heads; ++head)
            for (int d = 0; d < head_dim; ++d)
                reduced[static_cast<std::size_t>(row) * head_dim + d] +=
                    expanded[(static_cast<std::size_t>(row) * heads + head) * head_dim + d];
}

void update_params(std::vector<float> &params, const std::vector<float> &grads,
                   std::vector<float2> &state, float lr, int step, int sample_count)
{
    require(params.size() == grads.size() && params.size() == state.size() &&
                sample_count > 0 && step > 0,
            "Optimizer parameter, gradient, and state sizes do not match");
    const float inverseBeta1 = 1.0f / (1.0f - std::pow(beta1, step));
    const float inverseBeta2 = 1.0f / (1.0f - std::pow(beta2, step));
    const float4 beta = make_float4(beta1, beta2, inverseBeta1, inverseBeta2);
    for (std::size_t i = 0; i < params.size(); ++i)
        adam_update(params[i], state[i], grads[i] / sample_count, lr, beta);
}

void sync_tied_lm_head(transformermodel &m)
{
    std::vector<float> transposed(static_cast<std::size_t>(m.dim) * m.vocab_size);
    for (int token = 0; token < m.vocab_size; ++token)
        for (int d = 0; d < m.dim; ++d)
            transposed[static_cast<std::size_t>(d) * m.vocab_size + token] =
                m.tokenTable[static_cast<std::size_t>(token) * m.dim + d];
    m.lm_head.uploadCustomWeights(transposed);
    std::vector<float> zeroBias(static_cast<std::size_t>(m.vocab_size), 0.0f);
    m.lm_head.uploadCustomBiases(zeroBias);
}

template <typename T>
bool write_value(std::ofstream &file, const T &value)
{
    static_assert(std::is_trivially_copyable<T>::value, "checkpoint fields must be POD");
    file.write(reinterpret_cast<const char *>(&value), sizeof(T));
    return static_cast<bool>(file);
}

template <typename T>
bool read_value(std::ifstream &file, T &value)
{
    static_assert(std::is_trivially_copyable<T>::value, "checkpoint fields must be POD");
    file.read(reinterpret_cast<char *>(&value), sizeof(T));
    return static_cast<bool>(file);
}

template <typename T>
bool write_vector(std::ofstream &file, const std::vector<T> &values)
{
    static_assert(std::is_trivially_copyable<T>::value, "checkpoint vector fields must be POD");
    const std::uint64_t count = values.size();
    if (!write_value(file, count))
        return false;
    if (count != 0)
        file.write(reinterpret_cast<const char *>(values.data()),
                   static_cast<std::streamsize>(count * sizeof(T)));
    return static_cast<bool>(file);
}

template <typename T>
bool read_vector(std::ifstream &file, std::vector<T> &values, std::size_t expectedCount)
{
    static_assert(std::is_trivially_copyable<T>::value, "checkpoint vector fields must be POD");
    std::uint64_t count = 0;
    if (!read_value(file, count) || count != expectedCount)
        return false;
    std::vector<T> loaded(expectedCount);
    if (count != 0)
        file.read(reinterpret_cast<char *>(loaded.data()),
                  static_cast<std::streamsize>(count * sizeof(T)));
    if (!file)
        return false;
    values.swap(loaded);
    return true;
}

bool finite_values(const std::vector<float> &values)
{
    return std::all_of(values.begin(), values.end(), [](float value) {
        return std::isfinite(value);
    });
}

bool valid_adam_state(const std::vector<float2> &state)
{
    return std::all_of(state.begin(), state.end(), [](const float2 &value) {
        return std::isfinite(value.x) && std::isfinite(value.y) && value.y >= 0.0f;
    });
}

void update_checkpoint_addresses(transformermodel &m)
{
    for (transformerblock &block : m.blocks)
    {
        block.ffn_gate.update_checkpoint_address(block.checkpoint_gate.c_str());
        block.ffn_up.update_checkpoint_address(block.checkpoint_up.c_str());
        block.ffn_down.update_checkpoint_address(block.checkpoint_down.c_str());
    }
}

void set_checkpoint_directory(transformermodel &m, const std::filesystem::path &directory)
{
    m.checkpoint_directory = directory.string();
    for (std::size_t i = 0; i < m.blocks.size(); ++i)
    {
        const std::filesystem::path blockDirectory = directory / ("block_" + std::to_string(i));
        m.blocks[i].checkpoint_gate = (blockDirectory / "ffn_gate").string();
        m.blocks[i].checkpoint_up = (blockDirectory / "ffn_up").string();
        m.blocks[i].checkpoint_down = (blockDirectory / "ffn_down").string();
    }
    update_checkpoint_addresses(m);
}

bool write_custom_checkpoint(const std::filesystem::path &path,
                             const transformermodel &m)
{
    const std::filesystem::path temporaryPath = path.string() + ".tmp";
    std::ofstream file(temporaryPath, std::ios::binary | std::ios::trunc);
    if (!file)
        return false;
    const std::uint32_t version = kCheckpointVersion;
    const std::uint8_t useFlash = m.use_flash_attention ? 1 : 0;
    const std::uint64_t tokensSeen = m.tokens_seen;
    if (!file.write(kCheckpointMagic, sizeof(kCheckpointMagic)) ||
        !write_value(file, version) || !write_value(file, m.vocab_size) ||
        !write_value(file, m.dim) || !write_value(file, m.numheads) ||
        !write_value(file, m.num_layers) || !write_value(file, m.max_seq_len) ||
        !write_value(file, m.ffn_dim) ||
        !write_value(file, m.lr) || !write_value(file, m.adam_step) ||
        !write_value(file, m.completed_epochs) || !write_value(file, tokensSeen) ||
        !write_value(file, useFlash) ||
        !write_vector(file, m.tokenTable) || !write_vector(file, m.adam_tokenTable))
    {
        file.close();
        std::filesystem::remove(temporaryPath);
        return false;
    }
    for (const transformerblock &block : m.blocks)
    {
        if (!write_vector(file, block.Wq) || !write_vector(file, block.Wk) ||
            !write_vector(file, block.Wv) || !write_vector(file, block.Wo) ||
            !write_vector(file, block.rms_gamma1) || !write_vector(file, block.rms_gamma2) ||
            !write_vector(file, block.adam_Wq) || !write_vector(file, block.adam_Wk) ||
            !write_vector(file, block.adam_Wv) || !write_vector(file, block.adam_Wo) ||
            !write_vector(file, block.adam_rms_gamma1) ||
            !write_vector(file, block.adam_rms_gamma2))
        {
            file.close();
            std::filesystem::remove(temporaryPath);
            return false;
        }
    }
    file.close();
    if (!file)
    {
        std::filesystem::remove(temporaryPath);
        return false;
    }
    std::error_code error;
    std::filesystem::remove(path, error);
    error.clear();
    std::filesystem::rename(temporaryPath, path, error);
    if (error)
    {
        std::filesystem::remove(temporaryPath);
        return false;
    }
    return true;
}
} // namespace

void initilizemodel(transformermodel &m)
{
    require(m.dim >= 2 && m.dim <= 4096 && m.dim <= std::numeric_limits<int>::max() / 4,
            "Model dimension must be in [2, 4096]");
    require(m.lr > 0.0f && std::isfinite(m.lr), "Learning rate must be finite and positive");
    m.num_layers = m.num_layers > 0 ? m.num_layers : 1;
    m.ffn_dim = m.ffn_dim > 0 ? m.ffn_dim : m.dim * 4;
    require(valid_model_dimensions(m.vocab_size, m.dim, m.numheads,
                                   m.max_seq_len, m.ffn_dim) &&
                m.num_layers >= 1 && m.num_layers <= 64,
            "Invalid model configuration or attention/reference memory requirement");
    if (m.initialized)
        close_model(m);

    modelconfig config{};
    config.node_in = m.dim;
    config.node_out = m.ffn_dim;
    config.batchsize = m.max_seq_len;
    config.lr = m.lr;
    config.activation = activationType::silu;
    config.output_mode = outputmode::linearMse;
    config.network = {m.dim, m.ffn_dim};
    std::mt19937 rng(2026);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const float embeddingScale = 1.0f / std::sqrt(static_cast<float>(m.dim));
    const float projectionScale = std::sqrt(2.0f / (m.dim + m.dim));
    m.tokenTable.resize(static_cast<std::size_t>(m.vocab_size) * m.dim);
    for (float &value : m.tokenTable)
        value = normal(rng) * embeddingScale;
    m.adam_tokenTable.assign(m.tokenTable.size(), make_float2(0.0f, 0.0f));
    m.blocks.clear();
    m.blocks.reserve(m.num_layers);
    for (int index = 0; index < m.num_layers; ++index)
    {
        m.blocks.emplace_back();
        transformerblock &block = m.blocks.back();
        block.Wq.resize(static_cast<std::size_t>(m.dim) * m.dim);
        const int headDim = m.dim / m.numheads;
        block.Wk.resize(static_cast<std::size_t>(m.dim) * headDim);
        block.Wv.resize(block.Wk.size());
        block.Wo.resize(static_cast<std::size_t>(m.dim) * m.dim);
        for (std::vector<float> *weights : {&block.Wq, &block.Wk, &block.Wv, &block.Wo})
            for (float &value : *weights)
                value = normal(rng) * projectionScale;
        block.rms_gamma1.assign(m.dim, 1.0f);
        block.rms_gamma2.assign(m.dim, 1.0f);
        block.adam_Wq.assign(block.Wq.size(), make_float2(0.0f, 0.0f));
        block.adam_Wk.assign(block.Wk.size(), make_float2(0.0f, 0.0f));
        block.adam_Wv.assign(block.Wv.size(), make_float2(0.0f, 0.0f));
        block.adam_Wo.assign(block.Wo.size(), make_float2(0.0f, 0.0f));
        block.adam_rms_gamma1.assign(m.dim, make_float2(0.0f, 0.0f));
        block.adam_rms_gamma2.assign(m.dim, make_float2(0.0f, 0.0f));

        config.node_in = m.dim;
        config.node_out = m.ffn_dim;
        config.batchsize = m.max_seq_len;
        config.lr = m.lr;
        config.network = {m.dim, m.ffn_dim};
        config.checkpoint_adrs = nullptr;
        block.ffn_gate.init(config);
        block.ffn_up.init(config);
        config.node_in = m.ffn_dim;
        config.node_out = m.dim;
        config.network = {m.ffn_dim, m.dim};
        block.ffn_down.init(config);
        if (block.ffn_gate.layers.empty() || block.ffn_up.layers.empty() ||
            block.ffn_down.layers.empty())
        {
            close_model(m);
            throw std::runtime_error("noMlp block initialization failed");
        }
    }
    config.node_in = m.dim;
    config.node_out = m.vocab_size;
    config.network = {m.dim, m.vocab_size};
    config.output_mode = outputmode::softmaxCrossEntrophy;
    config.checkpoint_adrs = nullptr;
    m.lm_head.init(config);
    if (m.lm_head.layers.empty())
    {
        close_model(m);
        throw std::runtime_error("Tied vocabulary projection initialization failed");
    }
    m.adam_step = 1;
    m.initialized = true;
    set_checkpoint_directory(m, m.checkpoint_directory);
    sync_tied_lm_head(m);
}

void close_model(transformermodel &m)
{
    for (transformerblock &block : m.blocks)
    {
        block.ffn_gate.close();
        block.ffn_up.close();
        block.ffn_down.close();
        block.cached_x.clear();
        block.cached_Q.clear(); block.cached_K.clear(); block.cached_V.clear();
        block.cached_scores.clear(); block.cached_lse.clear(); block.cached_results.clear();
        block.cached_attn_residual.clear(); block.cached_norm1.clear();
        block.cached_gate.clear(); block.cached_up.clear(); block.cached_swiglu.clear();
        block.cached_ffn_residual.clear(); block.cached_norm2.clear();
        block.cached_rms1_inv.clear(); block.cached_rms2_inv.clear();
    }
    m.lm_head.close();
    m.initialized = false;
    m.cached_tokens.clear();
}

void update_learning_rate(transformermodel &m, float learning_rate)
{
    require(learning_rate > 0.0f && std::isfinite(learning_rate),
            "Learning rate must be finite and positive");
    m.lr = learning_rate;
    for (transformerblock &block : m.blocks)
    {
        block.ffn_gate.update_learning_rate(learning_rate);
        block.ffn_up.update_learning_rate(learning_rate);
        block.ffn_down.update_learning_rate(learning_rate);
    }
    m.lm_head.update_learning_rate(learning_rate);
}

void forward(transformermodel &m, const std::vector<int> &tokens,
             std::vector<float> &finalOutput)
{
    require(m.initialized, "Model must be initialized before forward");
    require(!tokens.empty() && tokens.size() <= static_cast<std::size_t>(m.max_seq_len),
            "Input sequence length must be in [1, max_seq_len]");
    for (int token : tokens)
        require(token >= 0 && token < m.vocab_size, "Input token ID is outside the model vocabulary");

    const int seq_len = static_cast<int>(tokens.size());
    const int dim = m.dim;
    std::vector<float> x(static_cast<std::size_t>(seq_len) * dim);
    for (int t = 0; t < seq_len; ++t)
        std::copy_n(m.tokenTable.begin() + static_cast<std::size_t>(tokens[t]) * dim,
                    dim, x.begin() + static_cast<std::size_t>(t) * dim);

    static bool flashChecked = false;
    static bool flashVerified = false;
    for (transformerblock &block : m.blocks)
    {
        block.cached_x = x;
        const int headDim = dim / m.numheads;
        std::vector<float> q, keyBase, valueBase, k, v;
        linear_projection(x, block.Wq, q, seq_len, dim, dim);
        linear_projection(x, block.Wk, keyBase, seq_len, dim, headDim);
        linear_projection(x, block.Wv, valueBase, seq_len, dim, headDim);
        apply_rope(q, seq_len, dim, m.numheads);
        apply_rope(keyBase, seq_len, headDim, 1);
        expand_multi_query(keyBase, k, seq_len, m.numheads, headDim);
        expand_multi_query(valueBase, v, seq_len, m.numheads, headDim);

        block.cached_scores.clear();
        block.cached_lse.clear();
        if (m.use_flash_attention)
        {
            if (!flashChecked)
            {
                flashVerified = flash_attention_self_test();
                flashChecked = true;
            }
            if (flashVerified && flash_attention_forward_cuda(q, k, v, seq_len, dim,
                                                              m.numheads, block.cached_results,
                                                              block.cached_lse))
                block.last_forward_used_flash = true;
            else
            {
                attention_reference(q, k, v, block.cached_scores, block.cached_results,
                                    seq_len, dim, m.numheads);
                block.last_forward_used_flash = false;
            }
        }
        else
        {
            attention_reference(q, k, v, block.cached_scores, block.cached_results,
                                seq_len, dim, m.numheads);
            block.last_forward_used_flash = false;
        }
        block.cached_Q = std::move(q);
        block.cached_K = std::move(k);
        block.cached_V = std::move(v);

        std::vector<float> projectedAttention;
        linear_projection(block.cached_results, block.Wo, projectedAttention,
                          seq_len, dim, dim);
        block.cached_attn_residual.resize(projectedAttention.size());
        for (std::size_t i = 0; i < projectedAttention.size(); ++i)
            block.cached_attn_residual[i] = projectedAttention[i] + x[i];

        rms_norm(block.cached_attn_residual, block.rms_gamma1, block.cached_norm1,
                 block.cached_rms1_inv, seq_len, dim);
        block.cached_gate = block.ffn_gate.forward(block.cached_norm1, seq_len);
        block.cached_up = block.ffn_up.forward(block.cached_norm1, seq_len);
        require(block.cached_gate.size() == static_cast<std::size_t>(seq_len) * m.ffn_dim &&
                    block.cached_up.size() == block.cached_gate.size(),
                "SwiGLU gate or up projection failed");
        block.cached_swiglu.resize(block.cached_gate.size());
        for (std::size_t i = 0; i < block.cached_swiglu.size(); ++i)
            block.cached_swiglu[i] = silu(block.cached_gate[i]) * block.cached_up[i];
        const std::vector<float> ffnOutput = block.ffn_down.forward(block.cached_swiglu, seq_len);
        require(ffnOutput.size() == static_cast<std::size_t>(seq_len) * dim,
                "SwiGLU down projection failed");
        block.cached_ffn_residual.resize(ffnOutput.size());
        for (std::size_t i = 0; i < ffnOutput.size(); ++i)
            block.cached_ffn_residual[i] = ffnOutput[i] + block.cached_norm1[i];
        rms_norm(block.cached_ffn_residual, block.rms_gamma2, block.cached_norm2,
                 block.cached_rms2_inv, seq_len, dim);
        x = block.cached_norm2;
    }

    require(!m.blocks.empty(), "Model must contain at least one transformer block");
    finalOutput = m.lm_head.forward(x, seq_len);
    require(finalOutput.size() == static_cast<std::size_t>(seq_len) * m.vocab_size,
            "Tied language-model head returned an invalid output size");
    m.last_forward_used_flash = m.blocks.back().last_forward_used_flash;
    m.cached_tokens = tokens;
}

float cross_entropy_loss(const std::vector<float> &probabilities,
                         const std::vector<int> &targets, int vocab_size)
{
    require(vocab_size > 0 && !targets.empty() &&
                probabilities.size() == targets.size() * static_cast<std::size_t>(vocab_size),
            "Cross-entropy input shape mismatch");
    double loss = 0.0;
    for (std::size_t t = 0; t < targets.size(); ++t)
    {
        require(targets[t] >= 0 && targets[t] < vocab_size,
                "Cross-entropy target is outside the vocabulary");
        const float probability = probabilities[t * vocab_size + targets[t]];
        require(std::isfinite(probability) && probability >= 0.0f && probability <= 1.0f,
                "Language-model head returned an invalid probability");
        loss -= std::log(std::max(probability, 1e-30f));
    }
    return static_cast<float>(loss / targets.size());
}

void backward(transformermodel &m, const std::vector<int> &targets)
{
    require(m.initialized && !m.cached_tokens.empty() &&
                targets.size() == m.cached_tokens.size(),
            "Backward requires a matching forward pass");
    const int rows = static_cast<int>(targets.size());
    const int dim = m.dim;
    const int head_dim = dim / m.numheads;
    require(!m.blocks.empty(), "Model must contain at least one transformer block");
    const transformerblock &lastBlock = m.blocks.back();
    std::vector<float> oneHot(targets.size() * static_cast<std::size_t>(m.vocab_size), 0.0f);
    for (std::size_t row = 0; row < targets.size(); ++row)
    {
        require(targets[row] >= 0 && targets[row] < m.vocab_size,
                "Training target is outside the model vocabulary");
        oneHot[row * m.vocab_size + targets[row]] = 1.0f;
    }
    m.lm_head.zero_grad();
    std::vector<float> dNorm2 = m.lm_head.backward(oneHot, rows, false);
    require(dNorm2.size() == lastBlock.cached_norm2.size(),
            "Tied language-model head backward failed");
    std::vector<float> headWeightGrad(static_cast<std::size_t>(dim) * m.vocab_size);
    require(cudaMemcpy(headWeightGrad.data(), m.lm_head.weights_grad,
                       headWeightGrad.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
            "Could not read tied language-model head gradients");
    std::vector<float> dTokenTable(m.tokenTable.size(), 0.0f);
    for (int d = 0; d < dim; ++d)
        for (int token = 0; token < m.vocab_size; ++token)
            dTokenTable[static_cast<std::size_t>(token) * dim + d] =
                headWeightGrad[static_cast<std::size_t>(d) * m.vocab_size + token];
    m.lm_head.zero_grad();

    for (std::size_t blockIndex = m.blocks.size(); blockIndex-- > 0;)
    {
        transformerblock &block = m.blocks[blockIndex];
        block.ffn_gate.zero_grad();
        block.ffn_up.zero_grad();
        block.ffn_down.zero_grad();

        std::vector<float> dFfnResidual, dGamma2;
        rms_norm_backward(block.cached_ffn_residual, block.cached_rms2_inv,
                          block.rms_gamma2, dNorm2, dFfnResidual, dGamma2, rows, dim);
        std::vector<float> dSwiglu = block.ffn_down.backward(dFfnResidual, rows, true);
        require(dSwiglu.size() == block.cached_swiglu.size(),
                "SwiGLU down-projection backward failed");
        std::vector<float> dGate(dSwiglu.size()), dUp(dSwiglu.size());
        for (std::size_t i = 0; i < dSwiglu.size(); ++i)
        {
            const float gateValue = block.cached_gate[i];
            const float activated = silu(gateValue);
            dGate[i] = dSwiglu[i] * block.cached_up[i] * silu_derivative(gateValue);
            dUp[i] = dSwiglu[i] * activated;
        }
        std::vector<float> dNorm1FromGate = block.ffn_gate.backward(dGate, rows, true);
        std::vector<float> dNorm1FromUp = block.ffn_up.backward(dUp, rows, true);
        require(dNorm1FromGate.size() == block.cached_norm1.size() &&
                    dNorm1FromUp.size() == block.cached_norm1.size(),
                "SwiGLU gate or up-projection backward failed");
        std::vector<float> dNorm1(dNorm1FromGate.size());
        for (std::size_t i = 0; i < dNorm1.size(); ++i)
            dNorm1[i] = dNorm1FromGate[i] + dNorm1FromUp[i] + dFfnResidual[i];

        std::vector<float> dAttnResidual, dGamma1;
        rms_norm_backward(block.cached_attn_residual, block.cached_rms1_inv,
                          block.rms_gamma1, dNorm1, dAttnResidual, dGamma1, rows, dim);
        std::vector<float> dAttentionOutput, dWo;
        linear_projection_backward(block.cached_results, block.Wo, dAttnResidual,
                                   dAttentionOutput, dWo, rows, dim, dim);

        std::vector<float> dQ, dKExpanded, dVExpanded;
        if (block.last_forward_used_flash)
        {
            if (!flash_attention_backward_cuda(block.cached_Q, block.cached_K, block.cached_V,
                                               block.cached_results, block.cached_lse,
                                               dAttentionOutput, rows, dim, m.numheads,
                                               dQ, dKExpanded, dVExpanded))
            {
                std::vector<float> fallbackScores, fallbackOutput;
                attention_reference(block.cached_Q, block.cached_K, block.cached_V,
                                    fallbackScores, fallbackOutput, rows, dim, m.numheads);
                attention_backward_reference(block.cached_Q, block.cached_K, block.cached_V,
                                             fallbackScores, dAttentionOutput,
                                             dQ, dKExpanded, dVExpanded, rows, dim, m.numheads);
                block.last_forward_used_flash = false;
                m.last_forward_used_flash = false;
            }
        }
        else
        {
            attention_backward_reference(block.cached_Q, block.cached_K, block.cached_V,
                                         block.cached_scores, dAttentionOutput,
                                         dQ, dKExpanded, dVExpanded, rows, dim, m.numheads);
        }
        std::vector<float> dK, dV;
        reduce_multi_query(dKExpanded, dK, rows, m.numheads, head_dim);
        reduce_multi_query(dVExpanded, dV, rows, m.numheads, head_dim);
        apply_rope_backward(dQ, rows, dim, m.numheads);
        apply_rope_backward(dK, rows, head_dim, 1);

        std::vector<float> dxQ, dxK, dxV, dWq, dWk, dWv;
        linear_projection_backward(block.cached_x, block.Wq, dQ,
                                   dxQ, dWq, rows, dim, dim);
        linear_projection_backward(block.cached_x, block.Wk, dK,
                                   dxK, dWk, rows, dim, head_dim);
        linear_projection_backward(block.cached_x, block.Wv, dV,
                                   dxV, dWv, rows, dim, head_dim);
        std::vector<float> dx = dAttnResidual;
        for (std::size_t i = 0; i < dx.size(); ++i)
            dx[i] += dxQ[i] + dxK[i] + dxV[i];

        update_params(block.Wq, dWq, block.adam_Wq, m.lr, m.adam_step, rows);
        update_params(block.Wk, dWk, block.adam_Wk, m.lr, m.adam_step, rows);
        update_params(block.Wv, dWv, block.adam_Wv, m.lr, m.adam_step, rows);
        update_params(block.Wo, dWo, block.adam_Wo, m.lr, m.adam_step, rows);
        update_params(block.rms_gamma1, dGamma1, block.adam_rms_gamma1,
                      m.lr, m.adam_step, rows);
        update_params(block.rms_gamma2, dGamma2, block.adam_rms_gamma2,
                      m.lr, m.adam_step, rows);
        block.ffn_gate.step();
        block.ffn_up.step();
        block.ffn_down.step();
        block.ffn_gate.zero_grad();
        block.ffn_up.zero_grad();
        block.ffn_down.zero_grad();
        dNorm2 = std::move(dx);
    }

    std::vector<float> dInputTokenTable;
    embedding_backward(m.cached_tokens, dNorm2, dInputTokenTable, dim, m.vocab_size);
    for (std::size_t i = 0; i < dTokenTable.size(); ++i)
        dTokenTable[i] += dInputTokenTable[i];
    update_params(m.tokenTable, dTokenTable, m.adam_tokenTable, m.lr, m.adam_step, rows);
    sync_tied_lm_head(m);
    ++m.adam_step;
    m.cached_tokens.clear();
}

void traingdata(const std::vector<int> &tokens, std::vector<int> &inputs,
                std::vector<int> &targets, int start, int seq_len)
{
    require(start >= 0 && seq_len > 0 &&
                static_cast<std::size_t>(start) + static_cast<std::size_t>(seq_len) < tokens.size(),
            "Invalid next-token training window");
    inputs.resize(seq_len);
    targets.resize(seq_len);
    for (int i = 0; i < seq_len; ++i)
    {
        inputs[i] = tokens[start + i];
        targets[i] = tokens[start + i + 1];
    }
}

namespace
{
int sample_next_token(const std::vector<float> &probabilities, int vocab_size,
                      float temperature, int top_k, std::mt19937 &rng)
{
    require(probabilities.size() >= static_cast<std::size_t>(vocab_size) && vocab_size > 0,
            "Invalid prediction vector");
    const std::size_t offset = probabilities.size() - vocab_size;
    int best = 0;
    for (int i = 1; i < vocab_size; ++i)
        if (probabilities[offset + i] > probabilities[offset + best])
            best = i;
    if (temperature <= 0.0f || top_k == 1)
        return best;

    std::vector<std::pair<float, int>> candidates;
    candidates.reserve(vocab_size);
    for (int i = 0; i < vocab_size; ++i)
    {
        const float p = std::max(probabilities[offset + i], 1e-30f);
        candidates.emplace_back(std::log(p) / temperature, i);
    }
    std::partial_sort(candidates.begin(), candidates.begin() + std::min(top_k > 0 ? top_k : vocab_size, vocab_size),
                      candidates.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    const int keep = top_k > 0 ? std::min(top_k, vocab_size) : vocab_size;
    const float maxLogit = candidates.front().first;
    std::vector<double> weights(keep);
    for (int i = 0; i < keep; ++i)
        weights[i] = std::exp(candidates[i].first - maxLogit);
    std::discrete_distribution<int> distribution(weights.begin(), weights.end());
    return candidates[distribution(rng)].second;
}
} // namespace

void generate(transformermodel &m, std::vector<int> &tokens, int new_tokens,
              float temperature, int top_k,
              const std::function<bool(int)> &on_token)
{
    require(m.initialized && !tokens.empty() && new_tokens >= 0 && top_k >= 0 &&
                std::isfinite(temperature) && temperature >= 0.0f,
            "Invalid generation request");
    for (int token : tokens)
        require(token >= 0 && token < m.vocab_size, "Prompt token is outside the model vocabulary");
    std::mt19937 rng(std::random_device{}());
    std::vector<int> context = tokens;
    std::vector<float> probabilities;
    for (int i = 0; i < new_tokens; ++i)
    {
        if (context.size() > static_cast<std::size_t>(m.max_seq_len))
            context.erase(context.begin(), context.end() - m.max_seq_len);
        forward(m, context, probabilities);
        const int next = sample_next_token(probabilities, m.vocab_size, temperature, top_k, rng);
        tokens.push_back(next);
        context.push_back(next);
        if (on_token && !on_token(next))
            break;
    }
    m.cached_tokens.clear();
}

bool save_model(const std::string &directory, transformermodel &m,
                const MergeRuleMap &mergeRules,
                const std::vector<MergePair> &mergeidx)
{
    try
    {
        require(m.initialized, "Cannot save an uninitialized model");
        const std::filesystem::path root(directory);
        if (root.empty())
            return false;
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        std::filesystem::path staging = root;
        staging += ".staging." + std::to_string(stamp);
        std::filesystem::path backup = root;
        backup += ".backup." + std::to_string(stamp);
        std::filesystem::create_directories(staging);
        set_checkpoint_directory(m, staging);

        if (!save_tokenizer(mergeRules, mergeidx, (staging / "tokenizer.txt").string()))
        {
            std::filesystem::remove_all(staging);
            set_checkpoint_directory(m, root);
            return false;
        }
        for (transformerblock &block : m.blocks)
            if (!block.ffn_gate.save_checkpoint() ||
                !block.ffn_up.save_checkpoint() ||
                !block.ffn_down.save_checkpoint())
            {
                std::filesystem::remove_all(staging);
                set_checkpoint_directory(m, root);
                return false;
            }
        if (!write_custom_checkpoint(staging / "model.bin", m))
        {
            std::filesystem::remove_all(staging);
            set_checkpoint_directory(m, root);
            return false;
        }

        std::error_code error;
        bool movedOldCheckpoint = false;
        if (std::filesystem::exists(root))
        {
            std::filesystem::rename(root, backup, error);
            if (error)
            {
                std::filesystem::remove_all(staging);
                set_checkpoint_directory(m, root);
                return false;
            }
            movedOldCheckpoint = true;
        }
        error.clear();
        std::filesystem::rename(staging, root, error);
        if (error)
        {
            if (movedOldCheckpoint)
            {
                std::error_code restoreError;
                std::filesystem::rename(backup, root, restoreError);
            }
            std::filesystem::remove_all(staging);
            set_checkpoint_directory(m, root);
            return false;
        }
        if (movedOldCheckpoint)
            std::filesystem::remove_all(backup, error);
        set_checkpoint_directory(m, root);
        return true;
    }
    catch (const std::exception &error)
    {
        set_checkpoint_directory(m, std::filesystem::path(directory));
        std::printf("noGPT: checkpoint save failed: %s\n", error.what());
        return false;
    }
}

bool load_model(const std::string &directory, transformermodel &m,
                MergeRuleMap &mergeRules, std::vector<MergePair> &mergeidx)
{
    transformermodel loaded;
    try
    {
        const std::filesystem::path root(directory);
        std::ifstream file(root / "model.bin", std::ios::binary);
        if (!file)
            return false;
        char magic[sizeof(kCheckpointMagic)]{};
        std::uint32_t version = 0;
        int vocab = 0, dim = 0, heads = 0, layers = 0, maxSeq = 0, ffnDim = 0;
        int adamStep = 0, epochs = 0;
        float lr = 0.01f;
        std::uint64_t tokensSeen = 0;
        std::uint8_t useFlash = 0;
        file.read(magic, sizeof(magic));
        if (!file || !std::equal(std::begin(magic), std::end(magic), std::begin(kCheckpointMagic)) ||
            !read_value(file, version) || version != kCheckpointVersion ||
            !read_value(file, vocab) || !read_value(file, dim) || !read_value(file, heads) ||
            !read_value(file, layers) || !read_value(file, maxSeq) ||
            !read_value(file, ffnDim) || !read_value(file, lr) ||
            !read_value(file, adamStep) || !read_value(file, epochs) ||
            !read_value(file, tokensSeen) || !read_value(file, useFlash))
            return false;
        if (!valid_model_dimensions(vocab, dim, heads, maxSeq, ffnDim) ||
            layers < 1 || layers > 64 || !std::isfinite(lr) || lr <= 0.0f ||
            adamStep < 1 || epochs < 0 || useFlash > 1)
            return false;

        loaded.vocab_size = vocab;
        loaded.dim = dim;
        loaded.numheads = heads;
        loaded.num_layers = layers;
        loaded.max_seq_len = maxSeq;
        loaded.ffn_dim = ffnDim;
        loaded.lr = lr;
        loaded.adam_step = adamStep;
        loaded.completed_epochs = epochs;
        loaded.tokens_seen = tokensSeen;
        loaded.use_flash_attention = useFlash != 0;
        loaded.checkpoint_directory = root.string();
        const std::size_t headDim = static_cast<std::size_t>(dim / heads);
        const std::size_t dim2 = static_cast<std::size_t>(dim) * dim;
        const std::size_t kvSize = static_cast<std::size_t>(dim) * headDim;
        const std::size_t tokenCount = static_cast<std::size_t>(vocab) * dim;
        std::vector<float> tokenTable;
        std::vector<float2> adamTokenTable;
        if (!read_vector(file, tokenTable, tokenCount) ||
            !read_vector(file, adamTokenTable, tokenCount))
            return false;
        if (!finite_values(tokenTable) || !valid_adam_state(adamTokenTable))
            return false;
        std::vector<transformerblock> storedBlocks(static_cast<std::size_t>(layers));
        for (transformerblock &block : storedBlocks)
        {
            if (!read_vector(file, block.Wq, dim2) || !read_vector(file, block.Wk, kvSize) ||
                !read_vector(file, block.Wv, kvSize) || !read_vector(file, block.Wo, dim2) ||
                !read_vector(file, block.rms_gamma1, dim) ||
                !read_vector(file, block.rms_gamma2, dim) ||
                !read_vector(file, block.adam_Wq, dim2) ||
                !read_vector(file, block.adam_Wk, kvSize) ||
                !read_vector(file, block.adam_Wv, kvSize) ||
                !read_vector(file, block.adam_Wo, dim2) ||
                !read_vector(file, block.adam_rms_gamma1, dim) ||
                !read_vector(file, block.adam_rms_gamma2, dim))
                return false;
            if (!finite_values(block.Wq) || !finite_values(block.Wk) ||
                !finite_values(block.Wv) || !finite_values(block.Wo) ||
                !finite_values(block.rms_gamma1) || !finite_values(block.rms_gamma2) ||
                !valid_adam_state(block.adam_Wq) || !valid_adam_state(block.adam_Wk) ||
                !valid_adam_state(block.adam_Wv) || !valid_adam_state(block.adam_Wo) ||
                !valid_adam_state(block.adam_rms_gamma1) ||
                !valid_adam_state(block.adam_rms_gamma2))
                return false;
        }
        if (file.peek() != std::ifstream::traits_type::eof())
            return false;
        file.close();

        MergeRuleMap loadedRules;
        std::vector<MergePair> loadedMerges;
        if (!loadtokenizer(loadedRules, loadedMerges, (root / "tokenizer.txt").string()) ||
            static_cast<int>(loadedMerges.size()) + 256 != vocab)
            return false;

        initilizemodel(loaded);
        loaded.tokenTable = std::move(tokenTable);
        loaded.adam_tokenTable = std::move(adamTokenTable);
        sync_tied_lm_head(loaded);
        for (std::size_t i = 0; i < loaded.blocks.size(); ++i)
        {
            transformerblock &destination = loaded.blocks[i];
            transformerblock &source = storedBlocks[i];
            destination.Wq = std::move(source.Wq);
            destination.Wk = std::move(source.Wk);
            destination.Wv = std::move(source.Wv);
            destination.Wo = std::move(source.Wo);
            destination.rms_gamma1 = std::move(source.rms_gamma1);
            destination.rms_gamma2 = std::move(source.rms_gamma2);
            destination.adam_Wq = std::move(source.adam_Wq);
            destination.adam_Wk = std::move(source.adam_Wk);
            destination.adam_Wv = std::move(source.adam_Wv);
            destination.adam_Wo = std::move(source.adam_Wo);
            destination.adam_rms_gamma1 = std::move(source.adam_rms_gamma1);
            destination.adam_rms_gamma2 = std::move(source.adam_rms_gamma2);
        }
        loaded.ffn_dim = ffnDim;
        loaded.adam_step = adamStep;
        loaded.completed_epochs = epochs;
        loaded.tokens_seen = tokensSeen;
        loaded.use_flash_attention = useFlash != 0;
        for (transformerblock &block : loaded.blocks)
        {
            if (!block.ffn_gate.load_checkpoint() ||
                !block.ffn_up.load_checkpoint() ||
                !block.ffn_down.load_checkpoint() ||
                block.ffn_gate.adam_step != adamStep ||
                block.ffn_up.adam_step != adamStep ||
                block.ffn_down.adam_step != adamStep)
            {
                close_model(loaded);
                return false;
            }
        }
        loaded.checkpoint_directory = root.string();
        update_checkpoint_addresses(loaded);

        if (m.initialized)
            close_model(m);
        m = std::move(loaded);
        update_checkpoint_addresses(m);
        mergeRules.swap(loadedRules);
        mergeidx.swap(loadedMerges);
        return true;
    }
    catch (const std::exception &error)
    {
        close_model(loaded);
        std::printf("noGPT: checkpoint load failed: %s\n", error.what());
        return false;
    }
}

std::size_t parameter_count(const transformermodel &m)
{
    std::size_t count = m.tokenTable.size();
    for (const transformerblock &block : m.blocks)
    {
        count += block.Wq.size() + block.Wk.size() + block.Wv.size() + block.Wo.size();
        count += block.rms_gamma1.size() + block.rms_gamma2.size();
        count += static_cast<std::size_t>(3) * m.dim * m.ffn_dim +
                 static_cast<std::size_t>(2) * m.ffn_dim + m.dim;
    }
    return count;
}

bool transformer_math_self_test()
{
    const auto close = [](float actual, float expected, float tolerance) {
        return std::isfinite(actual) && std::isfinite(expected) &&
               std::abs(actual - expected) <= tolerance * (1.0f + std::max(std::abs(actual), std::abs(expected)));
    };
    const auto finite_difference = [](auto loss, float value, float epsilon) {
        const float original = value;
        const float plus = loss(original + epsilon);
        const float minus = loss(original - epsilon);
        return (plus - minus) / (2.0f * epsilon);
    };
    constexpr float epsilon = 1e-3f;

    // RMSNorm input and scale gradients.
    {
        std::vector<float> x{0.2f, -0.4f, 0.7f, 1.1f, -0.3f, 0.6f, 0.9f, -0.2f};
        std::vector<float> gamma{0.8f, 1.1f, 0.9f, 1.2f};
        std::vector<float> dy{0.3f, -0.5f, 0.7f, 0.2f, -0.6f, 0.1f, 0.4f, -0.3f};
        std::vector<float> y, inv, dx, dgamma;
        rms_norm(x, gamma, y, inv, 2, 4);
        rms_norm_backward(x, inv, gamma, dy, dx, dgamma, 2, 4);
        const auto loss = [&](const std::vector<float> &values, const std::vector<float> &scales) {
            std::vector<float> result, inverse;
            rms_norm(values, scales, result, inverse, 2, 4);
            float total = 0.0f;
            for (std::size_t i = 0; i < result.size(); ++i)
                total += result[i] * dy[i];
            return total;
        };
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            auto changed = x;
            const float numeric = finite_difference([&](float value) {
                changed[i] = value;
                return loss(changed, gamma);
            }, x[i], epsilon);
            if (!close(dx[i], numeric, 2e-3f))
                return false;
        }
        for (std::size_t i = 0; i < gamma.size(); ++i)
        {
            auto changed = gamma;
            const float numeric = finite_difference([&](float value) {
                changed[i] = value;
                return loss(x, changed);
            }, gamma[i], epsilon);
            if (!close(dgamma[i], numeric, 2e-3f))
                return false;
        }
    }

    // RoPE's reverse rotation is its exact transpose Jacobian.
    {
        constexpr int seq = 3, dim = 8, heads = 2;
        std::vector<float> input(seq * dim), upstream(seq * dim);
        for (std::size_t i = 0; i < input.size(); ++i)
        {
            input[i] = std::sin(static_cast<float>(i) * 0.23f);
            upstream[i] = std::cos(static_cast<float>(i) * 0.19f);
        }
        std::vector<float> expected = upstream;
        apply_rope_backward(expected, seq, dim, heads);
        const auto loss = [&](const std::vector<float> &values) {
            auto rotated = values;
            apply_rope(rotated, seq, dim, heads);
            float total = 0.0f;
            for (std::size_t i = 0; i < rotated.size(); ++i)
                total += rotated[i] * upstream[i];
            return total;
        };
        for (std::size_t i = 0; i < input.size(); ++i)
        {
            auto changed = input;
            const float numeric = finite_difference([&](float value) {
                changed[i] = value;
                return loss(changed);
            }, input[i], epsilon);
            if (!close(expected[i], numeric, 2e-3f))
                return false;
        }
    }

    // SwiGLU gate and up branches.
    {
        std::vector<float> gate{-1.1f, -0.3f, 0.2f, 0.8f, 1.4f};
        std::vector<float> up{0.7f, -0.6f, 1.2f, 0.5f, -0.4f};
        std::vector<float> upstream{0.3f, 0.2f, -0.7f, 0.9f, -0.1f};
        for (std::size_t i = 0; i < gate.size(); ++i)
        {
            const float analyticGate = upstream[i] * up[i] * silu_derivative(gate[i]);
            const float analyticUp = upstream[i] * silu(gate[i]);
            const float numericGate = finite_difference([&](float value) {
                return silu(value) * up[i] * upstream[i];
            }, gate[i], epsilon);
            const float numericUp = finite_difference([&](float value) {
                return silu(gate[i]) * value * upstream[i];
            }, up[i], epsilon);
            if (!close(analyticGate, numericGate, 2e-3f) ||
                !close(analyticUp, numericUp, 2e-3f))
                return false;
        }
    }

    // Causal attention Q/K/V gradients and the causal mask.
    {
        constexpr int seq = 3, dim = 4, heads = 1;
        std::vector<float> q(seq * dim), k(seq * dim), v(seq * dim), dy(seq * dim);
        for (std::size_t i = 0; i < q.size(); ++i)
        {
            q[i] = std::sin(static_cast<float>(i) * 0.2f);
            k[i] = std::cos(static_cast<float>(i) * 0.16f);
            v[i] = std::sin(static_cast<float>(i) * 0.13f + 0.1f);
            dy[i] = std::cos(static_cast<float>(i) * 0.21f);
        }
        std::vector<float> scores, output;
        attention_reference(q, k, v, scores, output, seq, dim, heads);
        std::vector<float> dq, dk, dv;
        attention_backward_reference(q, k, v, scores, dy, dq, dk, dv, seq, dim, heads);
        const auto loss = [&](const std::vector<float> &query,
                              const std::vector<float> &keys,
                              const std::vector<float> &values) {
            std::vector<float> localScores, result;
            attention_reference(query, keys, values, localScores, result, seq, dim, heads);
            float total = 0.0f;
            for (std::size_t i = 0; i < result.size(); ++i)
                total += result[i] * dy[i];
            return total;
        };
        for (std::size_t i = 0; i < q.size(); ++i)
        {
            auto changed = q;
            const float numeric = finite_difference([&](float value) {
                changed[i] = value;
                return loss(changed, k, v);
            }, q[i], epsilon);
            if (!close(dq[i], numeric, 3e-3f))
                return false;
            changed = k;
            const float numericKey = finite_difference([&](float value) {
                changed[i] = value;
                return loss(q, changed, v);
            }, k[i], epsilon);
            if (!close(dk[i], numericKey, 3e-3f))
                return false;
            changed = v;
            const float numericValue = finite_difference([&](float value) {
                changed[i] = value;
                return loss(q, k, changed);
            }, v[i], epsilon);
            if (!close(dv[i], numericValue, 3e-3f))
                return false;
        }
        auto changedFuture = k;
        auto changedFutureV = v;
        for (int d = 0; d < dim; ++d)
        {
            changedFuture[dim + d] += 8.0f;
            changedFutureV[dim + d] -= 3.0f;
        }
        std::vector<float> futureScores, futureOutput;
        attention_reference(q, changedFuture, changedFutureV, futureScores,
                            futureOutput, seq, dim, heads);
        for (int d = 0; d < dim; ++d)
            if (!close(output[d], futureOutput[d], 1e-6f))
                return false;
    }
    return true;
}
