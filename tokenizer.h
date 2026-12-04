#pragma once

#include <map>
#include <string>
#include <utility>
#include <vector>

using MergePair = std::pair<int, int>;
using MergeRuleMap = std::map<MergePair, int>;

int bpe(std::vector<int> &tokens, MergeRuleMap &mergeRules,
        std::vector<MergePair> &mergeidx, int vocab_limit = 0,
        bool fill_vocabulary_limit = false);
int encode(std::vector<int> &tokens, const MergeRuleMap &mergeRules,
           const std::vector<MergePair> &mergeidx);
bool decode(std::vector<int> &tokens, const MergeRuleMap &mergeRules,
            const std::vector<MergePair> &mergeidx);
bool loadtokenizer(MergeRuleMap &mergeRules, std::vector<MergePair> &mergeidx,
                   const std::string &path = "tokenizer.txt");
bool save_tokenizer(const MergeRuleMap &mergeRules,
                    const std::vector<MergePair> &mergeidx,
                    const std::string &path = "tokenizer.txt");
bool get_tokens(std::vector<int> &tokens, const std::string &path = "data.txt");
