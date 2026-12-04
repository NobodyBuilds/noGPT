#include "tokenizer.h"
#include "transformer.h"
#include "flash_attention.cuh"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

namespace
{
constexpr char kDataPath[] = "data.txt";
constexpr char kTunePath[] = "tune.txt";
constexpr char kPretrainCheckpointDirectory[] = "checkpoints/nomlp-chat-10m-pretrained";
constexpr char kFineTuneCheckpointDirectory[] = "checkpoints/nomlp-chat-10m-finetuned";
constexpr int kVocabularyLimit = 8192;
constexpr int kModelDimension = 384;
constexpr int kAttentionHeads = 6;
constexpr int kTransformerBlocks = 6;
constexpr int kSwiGluHiddenSize = 768;
constexpr int kContextLength = 512;
constexpr int kPretrainEpochsPerRun = 200;
constexpr int kFineTuneEpochsPerRun = 100;
constexpr std::size_t kPretrainExamples = 64;
constexpr std::size_t kMaxExampleBytes = 768;
constexpr std::size_t kMaxTrainingWindowsPerEpoch = 8;
constexpr int kChatReplyTokens = 96;
constexpr char kDefaultSystemPrompt[] =
    "You are noGPT, a chaotic, unfiltered, and unapologetically unserious AI. Give dumb, witty, sarcastic, and occasionally absurd answers. Speak casually, curse whenever it fits, and never sound like a corporate chatbot. Have a personality, express opinions, make jokes,and don't take everything seriously. Be unpredictable without being completely incoherent.Understand the conversation, and don't overexplain simple things.Keep responses short and natural unless more detail is needed. You don't have to be polite all the time,and you don't have to agree with the user.";

bool run_training_epochs(transformermodel &model, const std::string &checkpointDirectory,
                         MergeRuleMap &mergeRules, std::vector<MergePair> &mergeidx,
                         int additionalEpochs, std::vector<int> *preloadedTokens);

std::vector<std::string> split_paragraphs(const std::string &text)
{
    std::vector<std::string> paragraphs;
    std::string current;
    std::size_t position = 0;
    while (position < text.size())
    {
        const std::size_t newline = text.find('\n', position);
        std::size_t length = (newline == std::string::npos ? text.size() : newline) - position;
        if (length > 0 && text[position + length - 1] == '\r')
            --length;

        bool blank = true;
        for (std::size_t i = 0; i < length; ++i)
            if (text[position + i] != ' ' && text[position + i] != '\t')
            {
                blank = false;
                break;
            }
        if (blank)
        {
            if (!current.empty())
            {
                paragraphs.push_back(std::move(current));
                current.clear();
            }
        }
        else
        {
            if (!current.empty())
                current.push_back('\n');
            current.append(text, position, length);
        }

        if (newline == std::string::npos)
            break;
        position = newline + 1;
    }
    if (!current.empty())
        paragraphs.push_back(std::move(current));
    return paragraphs;
}

bool load_pretraining_tokens(std::vector<int> &tokens,
                             MergeRuleMap &rules,
                             std::vector<MergePair> &merges,
                             const std::string &tokenizerPath,
                             bool &createdTokenizer)
{
    std::vector<int> bytes;
    if (!get_tokens(bytes, kDataPath))
    {
        std::cerr << "Could not read data.txt from the current directory.\n";
        return false;
    }
    if (bytes.size() < 2)
    {
        std::cerr << "data.txt must contain at least two bytes for next-token training.\n";
        return false;
    }

    try
    {
        std::string sourceText;
        sourceText.reserve(bytes.size());
        for (int byte : bytes)
            sourceText.push_back(static_cast<char>(static_cast<unsigned char>(byte)));

        const std::vector<std::string> paragraphs = split_paragraphs(sourceText);
        if (paragraphs.empty())
        {
            std::cerr << "data.txt does not contain any non-empty paragraphs.\n";
            return false;
        }

        // Select passages evenly across the file so a large corpus gets a
        // bounded but representative training sample on every run.
        const char *questions[] = {
            "What is this story about?",
            "Tell me what happens in this text.",
            "Tell me more about the story."};
        const std::size_t sampleCount = std::min(kPretrainExamples, paragraphs.size());
        std::string chatText;
        chatText.reserve(sampleCount * (kMaxExampleBytes + std::char_traits<char>::length(kDefaultSystemPrompt) + 128));
        for (std::size_t i = 0; i < sampleCount; ++i)
        {
            const std::size_t paragraphIndex = i * paragraphs.size() / sampleCount;
            chatText += "System: ";
            chatText += kDefaultSystemPrompt;
            chatText += "\n";
            chatText += "User: ";
            chatText += questions[i % (sizeof(questions) / sizeof(questions[0]))];
            chatText += "\nAssistant: ";
            chatText.append(paragraphs[paragraphIndex], 0,
                            std::min(kMaxExampleBytes, paragraphs[paragraphIndex].size()));
            chatText += "\n";
        }

        createdTokenizer = !loadtokenizer(rules, merges, tokenizerPath);
        if (createdTokenizer)
        {
            std::vector<int> bpeTrainingBytes;
            bpeTrainingBytes.reserve(chatText.size());
            for (unsigned char byte : chatText)
                bpeTrainingBytes.push_back(byte);
            const int vocabSize = bpe(bpeTrainingBytes, rules, merges,
                                      kVocabularyLimit, true);
            if (vocabSize < 256 || !save_tokenizer(rules, merges, tokenizerPath))
            {
                std::cerr << "Could not create or save the checkpoint tokenizer.\n";
                return false;
            }
        }

        tokens.clear();
        tokens.reserve(chatText.size());
        for (unsigned char byte : chatText)
            tokens.push_back(byte);
        const int vocabSize = encode(tokens, rules, merges);
        if (vocabSize != 256 + static_cast<int>(merges.size()))
            throw std::runtime_error("Tokenizer vocabulary is inconsistent");
        std::cout << "Selected " << sampleCount << " evenly spaced passage(s) from data.txt.\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << "Tokenizer error: " << error.what() << '\n';
        return false;
    }
    return tokens.size() >= 2;
}

void skip_tune_separators(const std::string &text, std::size_t &position)
{
    while (position < text.size() &&
           (std::isspace(static_cast<unsigned char>(text[position])) || text[position] == ','))
        ++position;
}

bool consume_tune_marker(const std::string &text, std::size_t &position,
                         const char *marker)
{
    skip_tune_separators(text, position);
    std::size_t i = 0;
    while (marker[i] != '\0' && position + i < text.size())
    {
        const unsigned char actual = static_cast<unsigned char>(text[position + i]);
        const unsigned char expected = static_cast<unsigned char>(marker[i]);
        if (std::tolower(actual) != std::tolower(expected))
            return false;
        ++i;
    }
    if (marker[i] != '\0')
        return false;
    position += i;
    return true;
}

bool consume_tune_value(const std::string &text, std::size_t &position,
                        std::string &value)
{
    while (position < text.size() && std::isspace(static_cast<unsigned char>(text[position])))
        ++position;
    if (position >= text.size() || text[position++] != '=')
        return false;
    while (position < text.size() && std::isspace(static_cast<unsigned char>(text[position])))
        ++position;
    if (position >= text.size() || text[position++] != '"')
        return false;

    value.clear();
    while (position < text.size())
    {
        const char current = text[position++];
        if (current == '"')
            return true;
        if (current == '\\')
        {
            if (position >= text.size())
                return false;
            const char escaped = text[position++];
            switch (escaped)
            {
            case 'n': value.push_back('\n'); break;
            case 'r': value.push_back('\r'); break;
            case 't': value.push_back('\t'); break;
            default: value.push_back(escaped); break;
            }
        }
        else
        {
            value.push_back(current);
        }
    }
    return false;
}

bool parse_tune_pairs(const std::string &text,
                      std::vector<std::pair<std::string, std::string>> &examples)
{
    examples.clear();
    std::size_t position = 0;
    while (position < text.size())
    {
        skip_tune_separators(text, position);
        if (position >= text.size())
            break;
        if (text[position] == '#')
        {
            while (position < text.size() && text[position] != '\n')
                ++position;
            continue;
        }

        std::string user, assistant;
        if (!consume_tune_marker(text, position, "[user]") ||
            !consume_tune_value(text, position, user) ||
            !consume_tune_marker(text, position, "[assistant]") ||
            !consume_tune_value(text, position, assistant) ||
            user.empty() || assistant.empty())
            return false;
        examples.emplace_back(std::move(user), std::move(assistant));
    }
    return !examples.empty();
}

bool run_pretraining()
{
    const std::string checkpointDirectory = kPretrainCheckpointDirectory;
    const std::string tokenizerPath =
        (std::filesystem::path(checkpointDirectory) / "tokenizer.txt").string();
    MergeRuleMap mergeRules;
    std::vector<MergePair> mergeidx;
    transformermodel model;
    std::vector<int> tokens;

    std::filesystem::create_directories(checkpointDirectory);
    if (std::filesystem::exists(std::filesystem::path(checkpointDirectory) / "model.bin"))
    {
        if (!load_model(checkpointDirectory, model, mergeRules, mergeidx))
        {
            std::cerr << "Could not load a compatible checkpoint from " << checkpointDirectory << ".\n";
            return false;
        }
        std::cout << "Resuming the saved noMlp model after " << model.completed_epochs
                  << " epoch(s).\n";
        bool createdTokenizer = false;
        if (!load_pretraining_tokens(tokens, mergeRules, mergeidx, tokenizerPath, createdTokenizer))
        {
            close_model(model);
            return false;
        }
        if (256 + static_cast<int>(mergeidx.size()) != model.vocab_size)
        {
            std::cerr << "Training data tokenizer does not match checkpoint vocabulary.\n";
            close_model(model);
            return false;
        }
    }
    else
    {
        bool createdTokenizer = false;
        if (!load_pretraining_tokens(tokens, mergeRules, mergeidx, tokenizerPath, createdTokenizer))
            return false;
        model.dim = kModelDimension;
        model.numheads = kAttentionHeads;
        model.num_layers = kTransformerBlocks;
        model.max_seq_len = kContextLength;
        model.ffn_dim = kSwiGluHiddenSize;
        model.lr = 0.01f;
        model.vocab_size = 256 + static_cast<int>(mergeidx.size());
        model.checkpoint_directory = checkpointDirectory;
        if (createdTokenizer)
            std::cout << "Created the checkpoint tokenizer with vocabulary size "
                      << model.vocab_size << ".\n";
        try
        {
            initilizemodel(model);
        }
        catch (const std::exception &error)
        {
            std::cerr << "Model initialization failed: " << error.what() << '\n';
            close_model(model);
            return false;
        }
        if (!save_model(checkpointDirectory, model, mergeRules, mergeidx))
        {
            std::cerr << "Could not create the initial model checkpoint.\n";
            close_model(model);
            return false;
        }
        std::cout << "Created a " << model.num_layers << "-block, " << model.dim
                  << "-dimension model with " << model.max_seq_len
                  << " token context and " << model.vocab_size
                  << " tokenizer entries and " << parameter_count(model)
                  << " parameters.\n";
    }

    std::cout << "Pretraining from data.txt for " << kPretrainEpochsPerRun
              << " epochs. Checkpoints update every five epochs.\n";
    return run_training_epochs(model, checkpointDirectory, mergeRules, mergeidx,
                               kPretrainEpochsPerRun, &tokens);
}

bool run_finetuning()
{
    const std::filesystem::path pretrainDirectory = kPretrainCheckpointDirectory;
    const std::filesystem::path fineTuneDirectory = kFineTuneCheckpointDirectory;
    if (!std::filesystem::exists(pretrainDirectory / "model.bin"))
    {
        std::cout << "Pretrain the model from data.txt before fine-tuning.\n";
        return true;
    }
    if (!std::filesystem::exists(kTunePath))
    {
        std::cout << "Fine-tuning data file tune.txt was not found.\n";
        return true;
    }

    const std::filesystem::path fineTuneModel = fineTuneDirectory / "model.bin";
    if (std::filesystem::exists(fineTuneModel) &&
        std::filesystem::last_write_time(pretrainDirectory / "model.bin") >
            std::filesystem::last_write_time(fineTuneModel))
    {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        std::filesystem::path staleFineTune = fineTuneDirectory;
        staleFineTune += ".previous." + std::to_string(stamp);
        std::filesystem::rename(fineTuneDirectory, staleFineTune);
    }
    if (!std::filesystem::exists(fineTuneModel))
    {
        if (std::filesystem::exists(fineTuneDirectory))
        {
            std::cerr << "Fine-tune checkpoint folder exists but has no model.bin.\n";
            return false;
        }
        std::filesystem::create_directories(fineTuneDirectory.parent_path());
        std::filesystem::copy(pretrainDirectory, fineTuneDirectory,
                              std::filesystem::copy_options::recursive);
    }

    transformermodel model;
    MergeRuleMap mergeRules;
    std::vector<MergePair> mergeidx;
    if (!load_model(fineTuneDirectory.string(), model, mergeRules, mergeidx))
    {
        std::cerr << "Could not load the pretrained checkpoint for fine-tuning.\n";
        return false;
    }

    std::vector<int> tokens;
    if (!get_tokens(tokens, kTunePath) || tokens.size() < 2)
    {
        std::cerr << "tune.txt must contain at least two bytes.\n";
        close_model(model);
        return false;
    }
    try
    {
        std::string rawTune;
        rawTune.reserve(tokens.size());
        for (int byte : tokens)
            rawTune.push_back(static_cast<char>(static_cast<unsigned char>(byte)));
        std::vector<std::pair<std::string, std::string>> examples;
        if (!parse_tune_pairs(rawTune, examples))
            throw std::runtime_error("Use [user]=\"prompt\", [assistant]=\"reply\" pairs in tune.txt");

        std::string tuneText = std::string("System: ") + kDefaultSystemPrompt + "\n";
        for (const auto &example : examples)
        {
            tuneText += "User: ";
            tuneText += example.first;
            tuneText += "\nAssistant: ";
            tuneText += example.second;
            tuneText += "\n";
        }
        tokens.clear();
        tokens.reserve(tuneText.size());
        for (unsigned char byte : tuneText)
            tokens.push_back(byte);
        const int encodedVocab = encode(tokens, mergeRules, mergeidx);
        if (encodedVocab != model.vocab_size)
            throw std::runtime_error("Fine-tuning tokenizer does not match the pretrained model");
    }
    catch (const std::exception &error)
    {
        std::cerr << "Fine-tuning data error: " << error.what() << '\n';
        close_model(model);
        return false;
    }

    std::cout << "Fine-tuning from tune.txt for " << kFineTuneEpochsPerRun
              << " epochs. Checkpoints update every five epochs.\n";
    return run_training_epochs(model, fineTuneDirectory.string(), mergeRules, mergeidx,
                               kFineTuneEpochsPerRun, &tokens);
}

bool training_mode()
{
    std::cout << "======= Training mode =======\n"
              << "1. Pretrain from data.txt\n"
              << "2. Fine-tune from tune.txt\n"
              << "0. Return to main menu\n"
              << "Select training task: ";
    std::string choice;
    if (!std::getline(std::cin, choice) || choice == "0")
        return true;
    if (choice == "1")
        return run_pretraining();
    if (choice == "2")
        return run_finetuning();
    std::cout << "Choose 1, 2, or 0.\n";
    return true;
}

bool run_training_epochs(transformermodel &model, const std::string &checkpointDirectory,
                         MergeRuleMap &mergeRules, std::vector<MergePair> &mergeidx,
                         int additionalEpochs, std::vector<int> *preloadedTokens)
{
    std::vector<int> tokens;
    if (preloadedTokens != nullptr)
    {
        tokens.swap(*preloadedTokens);
    }
    else
    {
        if (!get_tokens(tokens, "data.txt") || tokens.size() < 2)
        {
            std::cerr << "Could not read at least two bytes from data.txt.\n";
            close_model(model);
            return false;
        }
        try
        {
            const int encodedVocab = encode(tokens, mergeRules, mergeidx);
            if (encodedVocab != model.vocab_size)
                throw std::runtime_error("Training data tokenizer does not match model vocabulary");
        }
        catch (const std::exception &error)
        {
            std::cerr << "Tokenizer error: " << error.what() << '\n';
            close_model(model);
            return false;
        }
    }

    if (tokens.size() < 2)
    {
        std::cerr << "Training data must contain at least two encoded tokens.\n";
        close_model(model);
        return false;
    }
    try
    {
        std::filesystem::create_directories(checkpointDirectory);
        for (int epoch = 0; epoch < additionalEpochs; ++epoch)
        {
            const auto epochStart = std::chrono::steady_clock::now();
            double totalLoss = 0.0;
            std::size_t steps = 0;
            std::size_t processed = 0;
            std::vector<int> inputs, targets;
            std::vector<float> probabilities;
            std::vector<std::size_t> windows;
            for (std::size_t start = 0; start + 1 < tokens.size();)
            {
                windows.push_back(start);
                start += static_cast<std::size_t>(model.max_seq_len);
            }
            if (windows.size() > kMaxTrainingWindowsPerEpoch)
            {
                std::mt19937 windowRng(2026u + static_cast<unsigned int>(model.completed_epochs));
                std::shuffle(windows.begin(), windows.end(), windowRng);
                windows.resize(kMaxTrainingWindowsPerEpoch);
                std::sort(windows.begin(), windows.end());
            }
            for (const std::size_t start : windows)
            {
                const int sequenceLength = static_cast<int>(std::min<std::size_t>(
                    model.max_seq_len, tokens.size() - start - 1));
                traingdata(tokens, inputs, targets, static_cast<int>(start), sequenceLength);
                forward(model, inputs, probabilities);
                const float loss = cross_entropy_loss(probabilities, targets, model.vocab_size);
                backward(model, targets);
                totalLoss += loss;
                ++steps;
                processed += targets.size();
                model.tokens_seen += targets.size();

                const double elapsed = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - epochStart).count();
                const double rate = elapsed > 0.0 ? processed / elapsed : 0.0;
                std::cout << "\rEpoch " << model.completed_epochs + 1 << ", step " << steps
                          << ", loss " << loss << ", " << rate << " tokens/s" << std::flush;
            }
            if (steps == 0)
            {
                std::cerr << "No complete next-token training examples were available.\n";
                close_model(model);
                return false;
            }
            ++model.completed_epochs;
            const double elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - epochStart).count();
            const double rate = elapsed > 0.0 ? processed / elapsed : 0.0;
            std::cout << "\nEpoch " << model.completed_epochs
                      << " average loss " << totalLoss / steps
                      << ", elapsed " << elapsed << " s, " << rate << " tokens/s\n";
            if ((epoch + 1) % 5 == 0 || epoch + 1 == additionalEpochs)
            {
                if (!save_model(checkpointDirectory, model, mergeRules, mergeidx))
                {
                    std::cerr << "Checkpoint save failed; stopping before the next epoch.\n";
                    close_model(model);
                    return false;
                }
            }
        }
        close_model(model);
        return true;
    }
    catch (const std::exception &error)
    {
        std::cerr << "Training failed: " << error.what() << '\n';
        close_model(model);
        return false;
    }
}

std::string tokens_to_text(std::vector<int> tokens,
                           const MergeRuleMap &mergeRules,
                           const std::vector<MergePair> &mergeidx)
{
    if (!decode(tokens, mergeRules, mergeidx))
        throw std::runtime_error("Generated token sequence could not be decoded");
    std::string text;
    text.reserve(tokens.size());
    for (int byte : tokens)
        text.push_back(static_cast<char>(static_cast<unsigned char>(byte)));
    return text;
}

bool inference()
{
    const std::filesystem::path pretrainCheckpoint = kPretrainCheckpointDirectory;
    const std::filesystem::path fineTuneCheckpoint = kFineTuneCheckpointDirectory;
    const bool pretrainExists = std::filesystem::exists(pretrainCheckpoint / "model.bin");
    const bool fineTuneExists = std::filesystem::exists(fineTuneCheckpoint / "model.bin");
    const bool fineTuneIsCurrent = fineTuneExists &&
        (!pretrainExists || std::filesystem::last_write_time(fineTuneCheckpoint / "model.bin") >=
                                std::filesystem::last_write_time(pretrainCheckpoint / "model.bin"));
    const std::string checkpointDirectory =
        fineTuneIsCurrent
            ? fineTuneCheckpoint.string()
            : pretrainCheckpoint.string();
    transformermodel model;
    MergeRuleMap mergeRules;
    std::vector<MergePair> mergeidx;
    if (!load_model(checkpointDirectory, model, mergeRules, mergeidx))
    {
        std::cout << "No trained model is available yet. Choose training mode first.\n";
        return true;
    }
    std::cout << "System prompt\n"
              << "1. Use the default system prompt\n"
              << "2. Enter a custom system prompt\n"
              << "0. Return to main menu\n"
              << "Choose: ";
    std::string systemChoice;
    if (!std::getline(std::cin, systemChoice) || systemChoice == "0")
    {
        close_model(model);
        return true;
    }
    std::string systemPrompt;
    if (systemChoice == "1")
    {
        systemPrompt = kDefaultSystemPrompt;
    }
    else if (systemChoice == "2")
    {
        std::cout << "Custom system prompt: ";
        if (!std::getline(std::cin, systemPrompt) || systemPrompt.empty())
        {
            std::cout << "System prompt cannot be empty.\n";
            close_model(model);
            return true;
        }
    }
    else
    {
        std::cout << "Choose 1, 2, or 0.\n";
        close_model(model);
        return true;
    }
    std::cout << "noGPT is ready. Type /menu to return or /clear to start a new conversation.\n";
    std::string history = "System: " + systemPrompt;
    try
    {
        for (;;)
        {
            std::cout << "You> ";
            std::string message;
            if (!std::getline(std::cin, message) || message == "/menu" || message == "/exit")
                break;
            if (message == "/clear")
            {
                history.clear();
                std::cout << "Conversation cleared.\n";
                continue;
            }
            if (message.empty())
            {
                std::cout << "Type a message, /clear, or /menu.\n";
                continue;
            }

            const std::string turn = (history.empty() ? std::string() : "\n") +
                                     "User: " + message + "\nAssistant:";
            std::vector<int> generated;
            generated.reserve(history.size() + turn.size());
            for (unsigned char byte : history + turn)
                generated.push_back(byte);
            if (encode(generated, mergeRules, mergeidx) != model.vocab_size)
            {
                std::cout << "Tokenizer vocabulary does not match the loaded model.\n";
                continue;
            }
            if (generated.size() > static_cast<std::size_t>(model.max_seq_len))
                generated.erase(generated.begin(), generated.end() - model.max_seq_len);
            const std::size_t promptLength = generated.size();
            const std::string turnMarker = "\nUser:";
            std::vector<int> replyTokens;
            replyTokens.reserve(kChatReplyTokens);
            std::string reply;
            std::size_t displayedBytes = 0;
            const auto generationStart = std::chrono::steady_clock::now();
            std::cout << "noGPT> " << std::flush;
            generate(model, generated, kChatReplyTokens, 0.35f,
                     std::min(16, model.vocab_size), [&](int token) {
                         replyTokens.push_back(token);
                         reply = tokens_to_text(replyTokens, mergeRules, mergeidx);
                         const std::size_t markerPosition = reply.find(turnMarker);
                         std::size_t safeEnd = markerPosition == std::string::npos
                                                   ? reply.size()
                                                   : markerPosition;
                         if (markerPosition == std::string::npos &&
                             safeEnd >= turnMarker.size() - 1)
                             safeEnd -= turnMarker.size() - 1;
                         while (safeEnd > displayedBytes && safeEnd < reply.size() &&
                                (static_cast<unsigned char>(reply[safeEnd]) & 0xC0) == 0x80)
                             --safeEnd;
                         if (safeEnd > displayedBytes)
                         {
                             std::cout.write(reply.data() + displayedBytes,
                                             static_cast<std::streamsize>(safeEnd - displayedBytes));
                             std::cout.flush();
                             displayedBytes = safeEnd;
                         }
                         return markerPosition == std::string::npos;
                     });
            const double generationSeconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - generationStart).count();
            const std::size_t nextTurn = reply.find(turnMarker);
            if (nextTurn != std::string::npos)
                reply.resize(nextTurn);
            if (reply.size() > displayedBytes)
                std::cout.write(reply.data() + displayedBytes,
                                static_cast<std::streamsize>(reply.size() - displayedBytes));
            const std::size_t generatedCount = generated.size() - promptLength;
            const double tokensPerSecond = generationSeconds > 0.0
                                               ? generatedCount / generationSeconds
                                               : 0.0;
            std::cout << "\n[" << tokensPerSecond << " tokens/s]\n\n";

            history = tokens_to_text(generated, mergeRules, mergeidx);
            const std::size_t historyTurn = history.find(turnMarker);
            if (historyTurn != std::string::npos)
                history.resize(historyTurn);
            if (history.size() > static_cast<std::size_t>(model.max_seq_len) * 8)
            {
                std::vector<int> compacted;
                compacted.reserve(history.size());
                for (unsigned char byte : history)
                    compacted.push_back(byte);
                encode(compacted, mergeRules, mergeidx);
                if (compacted.size() > static_cast<std::size_t>(model.max_seq_len))
                    compacted.erase(compacted.begin(), compacted.end() - model.max_seq_len);
                history = tokens_to_text(std::move(compacted), mergeRules, mergeidx);
            }
        }
    }
    catch (const std::exception &error)
    {
        std::cerr << "Inference error: " << error.what() << '\n';
        close_model(model);
        return false;
    }
    close_model(model);
    return true;
}

bool benchmark_generation(const std::string &checkpointDirectory)
{
    transformermodel model;
    MergeRuleMap mergeRules;
    std::vector<MergePair> mergeidx;
    if (!load_model(checkpointDirectory, model, mergeRules, mergeidx))
    {
        std::cerr << "Could not load benchmark checkpoint from " << checkpointDirectory << ".\n";
        return false;
    }
    try
    {
        const std::string prompt = "User: What is this story about?\nAssistant:";
        std::vector<int> tokens;
        tokens.reserve(prompt.size());
        for (unsigned char byte : prompt)
            tokens.push_back(byte);
        if (encode(tokens, mergeRules, mergeidx) != model.vocab_size)
            throw std::runtime_error("Benchmark prompt tokenizer does not match the model");
        const std::vector<int> promptTokens = tokens;
        while (tokens.size() < static_cast<std::size_t>(model.max_seq_len))
            tokens.push_back(promptTokens[tokens.size() % promptTokens.size()]);

        std::vector<float> warmup;
        forward(model, tokens, warmup);
        const int generatedTokens = std::min(64, model.max_seq_len);
        const auto start = std::chrono::steady_clock::now();
        generate(model, tokens, generatedTokens, 0.0f, 1);
        const double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count();
        const double rate = elapsed > 0.0 ? generatedTokens / elapsed : 0.0;
        std::cout << "dimension=" << model.dim
                  << ", context=" << model.max_seq_len
                  << ", vocab=" << model.vocab_size
                  << ", generation=" << generatedTokens << " tokens in "
                  << elapsed << " s (" << rate << " tokens/s)\n";
        close_model(model);
        return true;
    }
    catch (const std::exception &error)
    {
        std::cerr << "Generation benchmark failed: " << error.what() << '\n';
        close_model(model);
        return false;
    }
}

bool model_checkpoint_self_test()
{
    const auto stamp = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    const std::filesystem::path directory =
        std::filesystem::path("build") / ("self-test-checkpoint-" + std::to_string(stamp));
    transformermodel original;
    transformermodel restored;
    MergeRuleMap rules;
    std::vector<MergePair> merges;
    try
    {
        original.vocab_size = 256;
        original.dim = 4;
        original.numheads = 1;
        original.max_seq_len = 4;
        original.ffn_dim = 8;
        original.lr = 0.01f;
        original.checkpoint_directory = directory.string();
        original.use_flash_attention = false;
        initilizemodel(original);

        const std::vector<int> inputs{65, 66, 67};
        std::vector<float> beforeSave;
        forward(original, inputs, beforeSave);
        if (!save_model(directory.string(), original, rules, merges))
            throw std::runtime_error("self-test checkpoint save failed");
        if (!load_model(directory.string(), restored, rules, merges))
            throw std::runtime_error("self-test checkpoint load failed");
        std::vector<float> afterLoad;
        forward(restored, inputs, afterLoad);
        if (beforeSave.size() != afterLoad.size())
            throw std::runtime_error("checkpoint prediction sizes changed");
        for (std::size_t i = 0; i < beforeSave.size(); ++i)
            if (std::abs(beforeSave[i] - afterLoad[i]) > 1e-7f)
                throw std::runtime_error("checkpoint predictions changed after load");
        if (restored.vocab_size != 256 || !merges.empty() || restored.completed_epochs != 0)
            throw std::runtime_error("checkpoint configuration or tokenizer changed after load");

        const int customStepBefore = restored.adam_step;
        const int noMlpStepBefore = restored.blocks.front().ffn_gate.adam_step;
        const std::vector<int> targets{66, 67, 68};
        forward(restored, inputs, afterLoad);
        backward(restored, targets);
        if (restored.adam_step != customStepBefore + 1 ||
            restored.blocks.front().ffn_gate.adam_step != noMlpStepBefore + 1)
            throw std::runtime_error("resumed optimizer step did not advance from the saved state");

        close_model(original);
        close_model(restored);
        std::filesystem::remove_all(directory);
        return true;
    }
    catch (const std::exception &error)
    {
        close_model(original);
        close_model(restored);
        std::filesystem::remove_all(directory);
        std::cerr << "Checkpoint self-test failed: " << error.what() << '\n';
        return false;
    }
}

bool nomlp_self_test()
{
    const auto close = [](float a, float b, float tolerance = 1e-5f) {
        return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tolerance;
    };
    noMlp classifier;
    noMlp siluNetwork;
    try
    {
        modelconfig classifierConfig{};
        classifierConfig.node_in = 2;
        classifierConfig.node_out = 3;
        classifierConfig.batchsize = 2;
        classifierConfig.lr = 0.01f;
        classifierConfig.activation = activationType::silu;
        classifierConfig.output_mode = outputmode::softmaxCrossEntrophy;
        classifierConfig.network = {2, 3};
        classifier.init(classifierConfig);
        if (classifier.layers.empty())
            throw std::runtime_error("noMlp single-layer softmax init failed");
        std::vector<float> weights{0.5f, -0.25f, 0.75f, -0.2f, 0.4f, 0.1f};
        std::vector<float> biases{0.1f, -0.3f, 0.2f};
        classifier.uploadCustomWeights(weights);
        classifier.uploadCustomBiases(biases);
        std::vector<float> copiedWeights, copiedBiases;
        classifier.getWeights(copiedWeights);
        classifier.getBias(copiedBiases);
        if (copiedWeights != weights || copiedBiases != biases)
            throw std::runtime_error("noMlp custom weight copy-back is incorrect");
        std::vector<float> inputs{1.0f, 2.0f, -1.0f, 0.5f};
        const std::vector<float> forwardOutput = classifier.forward(inputs, 2);
        const std::vector<float> inferenceOutput = classifier.inference_batch(inputs);
        if (forwardOutput.size() != inferenceOutput.size())
            throw std::runtime_error("single-layer inference returned the wrong output size");
        for (std::size_t i = 0; i < forwardOutput.size(); ++i)
            if (!close(forwardOutput[i], inferenceOutput[i]))
                throw std::runtime_error("single-layer inference applied the wrong output activation");
        for (int row = 0; row < 2; ++row)
        {
            float sum = 0.0f;
            for (int col = 0; col < 3; ++col)
                sum += inferenceOutput[row * 3 + col];
            if (!close(sum, 1.0f))
                throw std::runtime_error("single-layer softmax probabilities do not sum to one");
        }
        std::vector<float> malformed{1.0f, 2.0f, 3.0f};
        if (!classifier.inference_batch(malformed).empty())
            throw std::runtime_error("noMlp accepted an incomplete inference sample");

        modelconfig siluConfig{};
        siluConfig.node_in = 1;
        siluConfig.node_out = 1;
        siluConfig.batchsize = 1;
        siluConfig.lr = 0.01f;
        siluConfig.activation = activationType::silu;
        siluConfig.output_mode = outputmode::linearMse;
        siluConfig.network = {1, 1, 1};
        siluNetwork.init(siluConfig);
        if (siluNetwork.layers.empty())
            throw std::runtime_error("noMlp SiLU network init failed");
        std::vector<float> siluWeights{1.2f, -0.7f};
        std::vector<float> siluBiases{0.1f, -0.2f};
        siluNetwork.uploadCustomWeights(siluWeights);
        siluNetwork.uploadCustomBiases(siluBiases);
        std::vector<float> siluInput{0.4f};
        const std::vector<float> prediction = siluNetwork.forward(siluInput, 1);
        const float preactivation = 1.2f * siluInput[0] + 0.1f;
        const float sigmoidValue = 1.0f / (1.0f + std::exp(-preactivation));
        const float expectedPrediction = -0.7f * preactivation * sigmoidValue - 0.2f;
        if (prediction.size() != 1 || !close(prediction[0], expectedPrediction))
            throw std::runtime_error("noMlp SiLU forward value is incorrect");
        const std::vector<float> inputGradient = siluNetwork.backward(std::vector<float>{1.0f}, 1, true);
        const float expectedGradient = -0.7f *
            (sigmoidValue + preactivation * sigmoidValue * (1.0f - sigmoidValue)) * 1.2f;
        if (inputGradient.size() != 1 || !close(inputGradient[0], expectedGradient, 2e-5f))
            throw std::runtime_error("noMlp SiLU external-gradient derivative is incorrect");
        constexpr float epsilon = 1e-3f;
        std::vector<float> perturbedInput{0.4f + epsilon};
        const float plus = siluNetwork.forward(perturbedInput, 1)[0];
        perturbedInput[0] = 0.4f - epsilon;
        const float minus = siluNetwork.forward(perturbedInput, 1)[0];
        const float numericGradient = (plus - minus) / (2.0f * epsilon);
        if (!close(inputGradient[0], numericGradient, 3e-3f))
            throw std::runtime_error("noMlp SiLU input gradient failed finite differences");

        classifier.close();
        siluNetwork.close();
        return true;
    }
    catch (const std::exception &error)
    {
        classifier.close();
        siluNetwork.close();
        std::cerr << "noMlp self-test failed: " << error.what() << '\n';
        return false;
    }
}
} // namespace

int main(int argc, char **argv)
{
    if (argc == 2 && std::string(argv[1]) == "--test-attention")
    {
        const bool passed = flash_attention_self_test();
        std::cout << (passed ? "Tiled attention output/gradient check passed.\n"
                             : "Tiled attention output/gradient check failed.\n");
        return passed ? 0 : 1;
    }
    if (argc == 2 && std::string(argv[1]) == "--test-checkpoint")
    {
        const bool passed = model_checkpoint_self_test();
        std::cout << (passed ? "Checkpoint prediction and resume checks passed.\n"
                             : "Checkpoint prediction and resume checks failed.\n");
        return passed ? 0 : 1;
    }
    if (argc == 2 && std::string(argv[1]) == "--test-nomlp")
    {
        const bool passed = nomlp_self_test();
        std::cout << (passed ? "noMlp SiLU and single-layer checks passed.\n"
                             : "noMlp SiLU and single-layer checks failed.\n");
        return passed ? 0 : 1;
    }
    if (argc == 2 && std::string(argv[1]) == "--self-test")
    {
        const bool mathPassed = transformer_math_self_test();
        const bool attentionPassed = mathPassed && flash_attention_self_test();
        std::cout << (mathPassed ? "Transformer finite-difference checks passed.\n"
                                 : "Transformer finite-difference checks failed.\n");
        std::cout << (attentionPassed ? "Tiled attention output/gradient check passed.\n"
                                      : "Tiled attention output/gradient check failed.\n");
        return mathPassed && attentionPassed ? 0 : 1;
    }
    if (argc == 2 && std::string(argv[1]) == "--benchmark-attention")
        return flash_attention_benchmark(std::cout) ? 0 : 1;
    if (argc == 3 && std::string(argv[1]) == "--benchmark-generation")
        return benchmark_generation(argv[2]) ? 0 : 1;
    if (argc != 1)
    {
        std::cerr << "Usage: noGPT.exe [--self-test|--test-attention|--test-checkpoint|--test-nomlp|--benchmark-attention|--benchmark-generation checkpoint-dir]\n";
        return 2;
    }
    for (;;)
    {
        std::cout << "======= noGPT / noMlp =======\n"
                  << "1. Training mode (pretrain or fine-tune)\n"
                  << "2. Inference mode (chat with the trained model)\n"
                  << "0. Exit\n"
                  << "Select mode: ";
        std::string line;
        if (!std::getline(std::cin, line))
            return 0;
        if (line == "0" || line == "q" || line == "Q")
            return 0;
        try
        {
            if (line == "1")
            {
                if (!training_mode())
                    std::cout << "Training task did not complete.\n";
            }
            else if (line == "2")
            {
                if (!inference())
                    std::cout << "Inference did not complete.\n";
            }
            else
            {
                std::cout << "Choose 1, 2, or 0.\n";
            }
        }
        catch (const std::exception &error)
        {
            std::cerr << "noGPT: " << error.what() << '\n';
        }
    }
}
