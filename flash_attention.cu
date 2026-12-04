#include "flash_attention.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <ostream>
#include <vector>

namespace
{
constexpr int kQueryTile = 16;
constexpr int kKeyTile = 32;
constexpr int kMaxHeadDim = 128;

template <typename T>
class DeviceBuffer
{
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t count) { allocate(count); }
    ~DeviceBuffer() { if (pointer_ != nullptr) cudaFree(pointer_); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    bool allocate(std::size_t count)
    {
        if (pointer_ != nullptr)
        {
            cudaFree(pointer_);
            pointer_ = nullptr;
        }
        return count == 0 || cudaMalloc(reinterpret_cast<void **>(&pointer_), count * sizeof(T)) == cudaSuccess;
    }
    T *get() { return pointer_; }
    const T *get() const { return pointer_; }

private:
    T *pointer_ = nullptr;
};

__global__ void attention_forward_tiled_kernel(
    const float *__restrict__ q, const float *__restrict__ k,
    const float *__restrict__ v, float *__restrict__ output,
    float *__restrict__ log_sum_exp, int seq_len, int dim,
    int head_dim, int numheads)
{
    extern __shared__ float shared[];
    float *sharedK = shared;
    float *sharedV = shared + kKeyTile * head_dim;
    const int head = blockIdx.y;
    const int query = static_cast<int>(blockIdx.x) * kQueryTile + threadIdx.x;
    const bool active = query < seq_len;
    const float scale = rsqrtf(static_cast<float>(head_dim));
    float qrow[kMaxHeadDim];
    float accumulator[kMaxHeadDim];
    float rowMax = -CUDART_INF_F;
    float denominator = 0.0f;

    for (int d = 0; d < head_dim; ++d)
    {
        qrow[d] = active ? q[query * dim + head * head_dim + d] : 0.0f;
        accumulator[d] = 0.0f;
    }

    const int queryBlockEnd = min(seq_len, (static_cast<int>(blockIdx.x) + 1) * kQueryTile);
    for (int keyBase = 0; keyBase < queryBlockEnd; keyBase += kKeyTile)
    {
        const int tileElements = kKeyTile * head_dim;
        for (int linear = threadIdx.x; linear < tileElements; linear += blockDim.x)
        {
            const int tileRow = linear / head_dim;
            const int feature = linear % head_dim;
            const int key = keyBase + tileRow;
            const std::size_t source = static_cast<std::size_t>(key) * dim + head * head_dim + feature;
            sharedK[linear] = key < seq_len ? k[source] : 0.0f;
            sharedV[linear] = key < seq_len ? v[source] : 0.0f;
        }
        __syncthreads();

        if (active)
        {
            const int validKeys = min(kKeyTile, seq_len - keyBase);
            for (int tileKey = 0; tileKey < validKeys; ++tileKey)
            {
                const int key = keyBase + tileKey;
                if (key > query)
                    break;
                float score = 0.0f;
                for (int d = 0; d < head_dim; ++d)
                    score += qrow[d] * sharedK[tileKey * head_dim + d];
                score *= scale;
                const float nextMax = fmaxf(rowMax, score);
                const float oldScale = isinf(rowMax) ? 0.0f : __expf(rowMax - nextMax);
                const float probability = __expf(score - nextMax);
                denominator = denominator * oldScale + probability;
                for (int d = 0; d < head_dim; ++d)
                    accumulator[d] = accumulator[d] * oldScale +
                                     probability * sharedV[tileKey * head_dim + d];
                rowMax = nextMax;
            }
        }
        __syncthreads();
    }

    if (active)
    {
        const int row = head * seq_len + query;
        log_sum_exp[row] = rowMax + logf(denominator);
        for (int d = 0; d < head_dim; ++d)
            output[query * dim + head * head_dim + d] = accumulator[d] / denominator;
    }
}

__global__ void attention_backward_tiled_kernel(
    const float *__restrict__ q, const float *__restrict__ k,
    const float *__restrict__ v, const float *__restrict__ output,
    const float *__restrict__ log_sum_exp,
    const float *__restrict__ d_output, float *__restrict__ d_q,
    float *__restrict__ d_k, float *__restrict__ d_v,
    int seq_len, int dim, int head_dim, int numheads)
{
    extern __shared__ float shared[];
    float *sharedK = shared;
    float *sharedV = shared + kKeyTile * head_dim;
    __shared__ float dQuery[kMaxHeadDim];
    const int head = blockIdx.y;
    const int query = blockIdx.x;
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const int row = head * seq_len + query;
    const float lse = log_sum_exp[row];
    float rowDot = 0.0f;
    if (threadIdx.x == 0)
    {
        for (int d = 0; d < head_dim; ++d)
        {
            dQuery[d] = 0.0f;
            const int index = query * dim + head * head_dim + d;
            rowDot += d_output[index] * output[index];
        }
    }
    __syncthreads();

    for (int keyBase = 0; keyBase <= query; keyBase += kKeyTile)
    {
        const int tileElements = kKeyTile * head_dim;
        for (int linear = threadIdx.x; linear < tileElements; linear += blockDim.x)
        {
            const int tileRow = linear / head_dim;
            const int feature = linear % head_dim;
            const int key = keyBase + tileRow;
            const std::size_t source = static_cast<std::size_t>(key) * dim + head * head_dim + feature;
            sharedK[linear] = key < seq_len ? k[source] : 0.0f;
            sharedV[linear] = key < seq_len ? v[source] : 0.0f;
        }
        __syncthreads();

        if (threadIdx.x == 0)
        {
            const int validKeys = min(kKeyTile, seq_len - keyBase);
            for (int tileKey = 0; tileKey < validKeys; ++tileKey)
            {
                const int key = keyBase + tileKey;
                if (key > query)
                    break;
                float score = 0.0f;
                float dProbability = 0.0f;
                for (int d = 0; d < head_dim; ++d)
                {
                    const int qIndex = query * dim + head * head_dim + d;
                    score += q[qIndex] * sharedK[tileKey * head_dim + d];
                    dProbability += d_output[qIndex] * sharedV[tileKey * head_dim + d];
                }
                const float probability = __expf(score * scale - lse);
                const float dScore = probability * (dProbability - rowDot) * scale;
                for (int d = 0; d < head_dim; ++d)
                {
                    const int qIndex = query * dim + head * head_dim + d;
                    const int kIndex = key * dim + head * head_dim + d;
                    dQuery[d] += dScore * sharedK[tileKey * head_dim + d];
                    atomicAdd(&d_k[kIndex], dScore * q[qIndex]);
                    atomicAdd(&d_v[kIndex], probability * d_output[qIndex]);
                }
            }
        }
        __syncthreads();
    }

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
        d_q[query * dim + head * head_dim + d] = dQuery[d];
}

bool valid_inputs(const std::vector<float> &q, const std::vector<float> &k,
                  const std::vector<float> &v, int seq_len, int dim, int heads)
{
    return seq_len > 0 && dim > 0 && heads > 0 && dim % heads == 0 &&
           dim / heads <= kMaxHeadDim &&
           q.size() == static_cast<std::size_t>(seq_len) * dim &&
           k.size() == q.size() && v.size() == q.size();
}

void cpu_reference(const std::vector<float> &q, const std::vector<float> &k,
                   const std::vector<float> &v, int seq_len, int dim, int heads,
                   std::vector<float> &out, std::vector<float> &lse,
                   std::vector<float> *scoresOut)
{
    const int headDim = dim / heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(headDim));
    out.assign(q.size(), 0.0f);
    lse.assign(static_cast<std::size_t>(heads) * seq_len, 0.0f);
    if (scoresOut)
        scoresOut->assign(static_cast<std::size_t>(heads) * seq_len * seq_len, 0.0f);
    for (int h = 0; h < heads; ++h)
        for (int i = 0; i < seq_len; ++i)
        {
            std::vector<float> scores(i + 1);
            float maximum = -std::numeric_limits<float>::infinity();
            for (int j = 0; j <= i; ++j)
            {
                float score = 0.0f;
                for (int d = 0; d < headDim; ++d)
                    score += q[i * dim + h * headDim + d] * k[j * dim + h * headDim + d];
                scores[j] = score * scale;
                maximum = std::max(maximum, scores[j]);
            }
            double sum = 0.0;
            for (float &score : scores)
            {
                score = std::exp(score - maximum);
                sum += score;
            }
            lse[h * seq_len + i] = maximum + std::log(static_cast<float>(sum));
            for (int j = 0; j <= i; ++j)
            {
                const float probability = scores[j] / static_cast<float>(sum);
                if (scoresOut)
                    (*scoresOut)[(h * seq_len + i) * seq_len + j] = probability;
                for (int d = 0; d < headDim; ++d)
                    out[i * dim + h * headDim + d] += probability * v[j * dim + h * headDim + d];
            }
        }
}

void cpu_backward(const std::vector<float> &q, const std::vector<float> &k,
                  const std::vector<float> &v, const std::vector<float> &scores,
                  const std::vector<float> &dy, int seq_len, int dim, int heads,
                  std::vector<float> &dq, std::vector<float> &dk, std::vector<float> &dv)
{
    const int headDim = dim / heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(headDim));
    dq.assign(q.size(), 0.0f);
    dk.assign(k.size(), 0.0f);
    dv.assign(v.size(), 0.0f);
    for (int h = 0; h < heads; ++h)
        for (int i = 0; i < seq_len; ++i)
        {
            const int row = (h * seq_len + i) * seq_len;
            float softmaxDot = 0.0f;
            std::vector<float> dProb(i + 1, 0.0f);
            for (int j = 0; j <= i; ++j)
            {
                for (int d = 0; d < headDim; ++d)
                {
                    const int qi = i * dim + h * headDim + d;
                    const int vj = j * dim + h * headDim + d;
                    dProb[j] += dy[qi] * v[vj];
                    dv[vj] += scores[row + j] * dy[qi];
                }
                softmaxDot += dProb[j] * scores[row + j];
            }
            for (int j = 0; j <= i; ++j)
            {
                const float ds = scores[row + j] * (dProb[j] - softmaxDot) * scale;
                for (int d = 0; d < headDim; ++d)
                {
                    const int qi = i * dim + h * headDim + d;
                    const int kj = j * dim + h * headDim + d;
                    dq[qi] += ds * k[kj];
                    dk[kj] += ds * q[qi];
                }
            }
        }
}

bool close_vectors(const std::vector<float> &a, const std::vector<float> &b,
                   float tolerance)
{
    if (a.size() != b.size())
        return false;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        const float bound = tolerance * (1.0f + std::max(std::abs(a[i]), std::abs(b[i])));
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || std::abs(a[i] - b[i]) > bound)
            return false;
    }
    return true;
}
} // namespace

bool flash_attention_forward_cuda(const std::vector<float> &q,
                                  const std::vector<float> &k,
                                  const std::vector<float> &v,
                                  int seq_len, int dim, int numheads,
                                  std::vector<float> &output,
                                  std::vector<float> &log_sum_exp)
{
    if (!valid_inputs(q, k, v, seq_len, dim, numheads))
        return false;
    const int headDim = dim / numheads;
    const std::size_t tensorCount = static_cast<std::size_t>(seq_len) * dim;
    const std::size_t lseCount = static_cast<std::size_t>(seq_len) * numheads;
    DeviceBuffer<float> dQ(tensorCount), dK(tensorCount), dV(tensorCount);
    DeviceBuffer<float> dOutput(tensorCount), dLse(lseCount);
    if (!dQ.get() || !dK.get() || !dV.get() || !dOutput.get() || !dLse.get())
        return false;
    if (cudaMemcpy(dQ.get(), q.data(), tensorCount * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dK.get(), k.data(), tensorCount * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dV.get(), v.data(), tensorCount * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    const dim3 grid((seq_len + kQueryTile - 1) / kQueryTile, numheads);
    const std::size_t sharedBytes = static_cast<std::size_t>(2) * kKeyTile * headDim * sizeof(float);
    attention_forward_tiled_kernel<<<grid, kQueryTile, sharedBytes>>>(
        dQ.get(), dK.get(), dV.get(), dOutput.get(), dLse.get(),
        seq_len, dim, headDim, numheads);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess)
        return false;
    output.resize(tensorCount);
    log_sum_exp.resize(lseCount);
    return cudaMemcpy(output.data(), dOutput.get(), tensorCount * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
           cudaMemcpy(log_sum_exp.data(), dLse.get(), lseCount * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool flash_attention_backward_cuda(const std::vector<float> &q,
                                   const std::vector<float> &k,
                                   const std::vector<float> &v,
                                   const std::vector<float> &output,
                                   const std::vector<float> &log_sum_exp,
                                   const std::vector<float> &d_output,
                                   int seq_len, int dim, int numheads,
                                   std::vector<float> &d_q,
                                   std::vector<float> &d_k,
                                   std::vector<float> &d_v)
{
    if (!valid_inputs(q, k, v, seq_len, dim, numheads) ||
        output.size() != q.size() || d_output.size() != q.size() ||
        log_sum_exp.size() != static_cast<std::size_t>(seq_len) * numheads)
        return false;
    const int headDim = dim / numheads;
    const std::size_t tensorCount = q.size();
    const std::size_t lseCount = log_sum_exp.size();
    DeviceBuffer<float> dQInput(tensorCount), dKInput(tensorCount), dVInput(tensorCount);
    DeviceBuffer<float> dGradQ(tensorCount), dGradK(tensorCount), dGradV(tensorCount);
    DeviceBuffer<float> dOutput(tensorCount), dLse(lseCount), dDy(tensorCount);
    if (!dQInput.get() || !dKInput.get() || !dVInput.get() || !dGradQ.get() ||
        !dGradK.get() || !dGradV.get() || !dOutput.get() || !dLse.get() || !dDy.get())
        return false;
    if (cudaMemcpy(dQInput.get(), q.data(), tensorCount * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dKInput.get(), k.data(), tensorCount * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dVInput.get(), v.data(), tensorCount * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dOutput.get(), output.data(), tensorCount * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dLse.get(), log_sum_exp.data(), lseCount * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dDy.get(), d_output.data(), tensorCount * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    if (cudaMemset(dGradQ.get(), 0, tensorCount * sizeof(float)) != cudaSuccess ||
        cudaMemset(dGradK.get(), 0, tensorCount * sizeof(float)) != cudaSuccess ||
        cudaMemset(dGradV.get(), 0, tensorCount * sizeof(float)) != cudaSuccess)
        return false;
    const dim3 grid(seq_len, numheads);
    const std::size_t sharedBytes = static_cast<std::size_t>(2) * kKeyTile * headDim * sizeof(float);
    attention_backward_tiled_kernel<<<grid, 16, sharedBytes>>>(
        dQInput.get(), dKInput.get(), dVInput.get(), dOutput.get(), dLse.get(), dDy.get(),
        dGradQ.get(), dGradK.get(), dGradV.get(), seq_len, dim, headDim, numheads);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess)
        return false;
    d_q.resize(tensorCount); d_k.resize(tensorCount); d_v.resize(tensorCount);
    return cudaMemcpy(d_q.data(), dGradQ.get(), tensorCount * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
           cudaMemcpy(d_k.data(), dGradK.get(), tensorCount * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
           cudaMemcpy(d_v.data(), dGradV.get(), tensorCount * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool flash_attention_self_test()
{
    constexpr int seq = 5;
    constexpr int dim = 8;
    constexpr int heads = 2;
    std::vector<float> q(seq * dim), k(seq * dim), v(seq * dim), dy(seq * dim);
    for (std::size_t i = 0; i < q.size(); ++i)
    {
        q[i] = std::sin(static_cast<float>(i) * 0.17f);
        k[i] = std::cos(static_cast<float>(i) * 0.11f);
        v[i] = std::sin(static_cast<float>(i) * 0.07f + 0.3f);
        dy[i] = std::cos(static_cast<float>(i) * 0.13f - 0.2f);
    }
    std::vector<float> actual, actualLse, expected, expectedLse, scores;
    if (!flash_attention_forward_cuda(q, k, v, seq, dim, heads, actual, actualLse))
        return false;
    cpu_reference(q, k, v, seq, dim, heads, expected, expectedLse, &scores);
    if (!close_vectors(actual, expected, 2e-4f) || !close_vectors(actualLse, expectedLse, 2e-4f))
        return false;

    std::vector<float> adq, adk, adv, edq, edk, edv;
    if (!flash_attention_backward_cuda(q, k, v, actual, actualLse, dy,
                                       seq, dim, heads, adq, adk, adv))
        return false;
    cpu_backward(q, k, v, scores, dy, seq, dim, heads, edq, edk, edv);
    return close_vectors(adq, edq, 5e-4f) && close_vectors(adk, edk, 5e-4f) &&
           close_vectors(adv, edv, 5e-4f);
}

bool flash_attention_benchmark(std::ostream &stream)
{
    constexpr int dim = 64;
    constexpr int heads = 4;
    stream << "seq_len,reference_ms,tiled_cuda_ms,naive_score_mib,tiled_attention_scratch_mib\n";
    for (int seq : {32, 64, 128, 256, 512})
    {
        std::vector<float> q(static_cast<std::size_t>(seq) * dim);
        std::vector<float> k(q.size()), v(q.size());
        for (std::size_t i = 0; i < q.size(); ++i)
        {
            q[i] = std::sin(static_cast<float>(i) * 0.013f);
            k[i] = std::cos(static_cast<float>(i) * 0.017f);
            v[i] = std::sin(static_cast<float>(i) * 0.019f + 0.2f);
        }

        std::vector<float> referenceScores, referenceOutput;
        const auto referenceStart = std::chrono::steady_clock::now();
        cpu_reference(q, k, v, seq, dim, heads, referenceOutput, referenceScores, nullptr);
        const double referenceMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - referenceStart).count();

        std::vector<float> tiledOutput, lse;
        if (!flash_attention_forward_cuda(q, k, v, seq, dim, heads, tiledOutput, lse))
        {
            stream << "CUDA attention benchmark failed at sequence length " << seq << ".\n";
            return false;
        }
        if (!close_vectors(tiledOutput, referenceOutput, 3e-4f))
        {
            stream << "CUDA attention output comparison failed at sequence length " << seq << ".\n";
            return false;
        }
        constexpr int repeats = 3;
        const auto tiledStart = std::chrono::steady_clock::now();
        for (int repeat = 0; repeat < repeats; ++repeat)
            if (!flash_attention_forward_cuda(q, k, v, seq, dim, heads, tiledOutput, lse))
                return false;
        const double tiledMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tiledStart).count() / repeats;
        const double naiveMiB = static_cast<double>(heads) * seq * seq * sizeof(float) /
                                (1024.0 * 1024.0);
        const double tiledScratchMiB =
            (static_cast<double>(heads) * seq * sizeof(float) +
             2.0 * kKeyTile * (dim / heads) * sizeof(float)) /
            (1024.0 * 1024.0);
        stream << seq << ',' << std::fixed << std::setprecision(3)
               << referenceMs << ',' << tiledMs << ',' << naiveMiB << ','
               << tiledScratchMiB << '\n';
    }
    stream << "Timings include host/device allocation and copies; scratch sizes are theoretical.\n";
    return true;
}
