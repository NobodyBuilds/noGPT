#include "tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace
{
constexpr int kByteVocabulary = 256;

bool valid_token_ids(const std::vector<int> &tokens, int vocabulary_size)
{
    return std::all_of(tokens.begin(), tokens.end(), [vocabulary_size](int id) {
        return id >= 0 && id < vocabulary_size;
    });
}
}

int bpe(std::vector<int> &tokens, MergeRuleMap &mergeRules,
        std::vector<MergePair> &mergeidx, int vocab_limit,
        bool fill_vocabulary_limit)
{
    if (vocab_limit != 0 && vocab_limit < kByteVocabulary)
        throw std::invalid_argument("Tokenizer vocabulary limit must be at least 256");
    if (!valid_token_ids(tokens, kByteVocabulary))
        throw std::out_of_range("BPE input must contain byte token IDs in [0, 255]");

    mergeRules.clear();
    mergeidx.clear();
    while (tokens.size() >= 2 &&
           (vocab_limit == 0 || kByteVocabulary + static_cast<int>(mergeidx.size()) < vocab_limit))
    {
        std::map<MergePair, int> counts;
        for (std::size_t i = 0; i + 1 < tokens.size(); ++i)
            ++counts[{tokens[i], tokens[i + 1]}];

        MergePair bestPair{0, 0};
        int bestCount = 0;
        for (const auto &entry : counts)
        {
            if (entry.second > bestCount)
            {
                bestPair = entry.first;
                bestCount = entry.second;
            }
        }
        if (bestCount == 0 || (bestCount == 1 && !fill_vocabulary_limit))
            break;

        const int newId = kByteVocabulary + static_cast<int>(mergeidx.size());
        mergeidx.push_back(bestPair);
        mergeRules.emplace(bestPair, newId);

        std::vector<int> merged;
        merged.reserve(tokens.size());
        for (std::size_t i = 0; i < tokens.size(); ++i)
        {
            if (i + 1 < tokens.size() && tokens[i] == bestPair.first &&
                tokens[i + 1] == bestPair.second)
            {
                merged.push_back(newId);
                ++i;
            }
            else
            {
                merged.push_back(tokens[i]);
            }
        }
        tokens.swap(merged);
    }
    return kByteVocabulary + static_cast<int>(mergeidx.size());
}

int encode(std::vector<int> &tokens, const MergeRuleMap &mergeRules,
           const std::vector<MergePair> &mergeidx)
{
    for (std::size_t rank = 0; rank < mergeidx.size(); ++rank)
    {
        const auto rule = mergeRules.find(mergeidx[rank]);
        const int expectedId = kByteVocabulary + static_cast<int>(rank);
        if (rule == mergeRules.end() || rule->second != expectedId ||
            mergeidx[rank].first < 0 || mergeidx[rank].second < 0 ||
            mergeidx[rank].first >= expectedId || mergeidx[rank].second >= expectedId)
            throw std::invalid_argument("Tokenizer merge rules are inconsistent");

        std::vector<int> merged;
        merged.reserve(tokens.size());
        for (std::size_t i = 0; i < tokens.size(); ++i)
        {
            if (i + 1 < tokens.size() && tokens[i] == mergeidx[rank].first &&
                tokens[i + 1] == mergeidx[rank].second)
            {
                merged.push_back(expectedId);
                ++i;
            }
            else
            {
                merged.push_back(tokens[i]);
            }
        }
        tokens.swap(merged);
    }

    const int vocabularySize = kByteVocabulary + static_cast<int>(mergeidx.size());
    if (!valid_token_ids(tokens, vocabularySize))
        throw std::out_of_range("Encoded text contains a token outside the vocabulary");
    return vocabularySize;
}

bool decode(std::vector<int> &tokens, const MergeRuleMap &mergeRules,
            const std::vector<MergePair> &mergeidx)
{
    const int vocabularySize = kByteVocabulary + static_cast<int>(mergeidx.size());
    if (!valid_token_ids(tokens, vocabularySize))
        return false;

    for (std::size_t rank = mergeidx.size(); rank-- > 0;)
    {
        const int mergedId = kByteVocabulary + static_cast<int>(rank);
        const auto rule = mergeRules.find(mergeidx[rank]);
        if (rule == mergeRules.end() || rule->second != mergedId)
            return false;

        std::vector<int> expanded;
        expanded.reserve(tokens.size());
        for (int id : tokens)
        {
            if (id == mergedId)
            {
                expanded.push_back(mergeidx[rank].first);
                expanded.push_back(mergeidx[rank].second);
            }
            else
            {
                expanded.push_back(id);
            }
        }
        tokens.swap(expanded);
    }
    return valid_token_ids(tokens, kByteVocabulary);
}

bool loadtokenizer(MergeRuleMap &mergeRules, std::vector<MergePair> &mergeidx,
                   const std::string &path)
{
    mergeRules.clear();
    mergeidx.clear();
    std::ifstream file(path);
    if (!file)
        return false;

    std::string line;
    int expectedId = kByteVocabulary;
    while (std::getline(file, line))
    {
        if (line.empty())
            continue;
        std::istringstream row(line);
        int left = -1, right = -1, id = -1;
        char plus = 0, equal = 0;
        std::string trailing;
        if (!(row >> left >> plus >> right >> equal >> id) || plus != '+' || equal != '=' ||
            (row >> trailing) || id != expectedId || left < 0 || right < 0 ||
            left >= id || right >= id || mergeRules.count({left, right}) != 0)
        {
            mergeRules.clear();
            mergeidx.clear();
            return false;
        }
        const MergePair pair{left, right};
        mergeRules.emplace(pair, id);
        mergeidx.push_back(pair);
        ++expectedId;
    }
    if (!file.eof())
    {
        mergeRules.clear();
        mergeidx.clear();
        return false;
    }
    return true;
}

bool save_tokenizer(const MergeRuleMap &mergeRules,
                    const std::vector<MergePair> &mergeidx,
                    const std::string &path)
{
    const std::string temporaryPath = path + ".tmp";
    {
        std::ofstream file(temporaryPath, std::ios::trunc);
        if (!file)
            return false;
        for (std::size_t rank = 0; rank < mergeidx.size(); ++rank)
        {
            const auto rule = mergeRules.find(mergeidx[rank]);
            const int expectedId = kByteVocabulary + static_cast<int>(rank);
            if (rule == mergeRules.end() || rule->second != expectedId ||
                mergeidx[rank].first < 0 || mergeidx[rank].second < 0 ||
                mergeidx[rank].first >= expectedId || mergeidx[rank].second >= expectedId)
                return false;
            file << mergeidx[rank].first << " + " << mergeidx[rank].second
                 << " = " << expectedId << '\n';
        }
        file.close();
        if (!file)
            return false;
    }
    std::remove(path.c_str());
    if (std::rename(temporaryPath.c_str(), path.c_str()) != 0)
    {
        std::remove(temporaryPath.c_str());
        return false;
    }
    return true;
}

bool get_tokens(std::vector<int> &tokens, const std::string &path)
{
    tokens.clear();
    std::ifstream file(path, std::ios::binary);
    if (!file)
        return false;
    char byte = 0;
    while (file.get(byte))
        tokens.push_back(static_cast<unsigned char>(byte));
    return file.eof();
}
