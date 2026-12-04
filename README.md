# noGPT

noGPT is a compact conversational language-model showcase trained with the integrated **noMlp** CUDA library.

## Build and start

Requirements: Windows 10/11, an NVIDIA GPU with CUDA Toolkit, and Visual Studio 2022 C++ x64 build tools.

```powershell
.\build.bat
.\noGPT.exe
```

The build uses optimized CUDA and MSVC release settings. Run the executable from the project folder so `data.txt`, `tune.txt`, and `checkpoints/` resolve correctly.

## Modes

The main menu has two modes:

1. **Training** opens a short task menu:
   - **Pretrain** reads `data.txt`; the first run creates the model and tokenizer. Later runs continue pretraining automatically.
   - **Fine-tune** reads `tune.txt` and continues from the pretrained checkpoint. A starter conversation file is included and can be replaced or extended.

   Pretraining samples up to 64 passages evenly across `data.txt`, with at most eight training windows per epoch; this keeps sessions bounded for large files. It runs 20 epochs per selection. Fine-tuning runs 10 epochs. Both save resumable checkpoints every five epochs. Hyperparameters are preset; there are no model-size, learning-rate, epoch, or context questions.
2. **Inference** lets you use the default system prompt or enter a custom system prompt, then starts a chat loop. Type `/clear` to reset the conversation or `/menu` to return. The app retains up to 512 tokens of recent context and chooses generation settings automatically.

Press `0` at either menu to return or exit. Pretraining is saved to `checkpoints/nomlp-chat-10m-pretrained`; fine-tuning uses a separate copy at `checkpoints/nomlp-chat-10m-finetuned`. Inference prefers the fine-tuned checkpoint when it exists, otherwise it uses the pretrained one.

## Model profile

The fixed model has 384 dimensions, six transformer blocks, six query heads, a 512-token context, an 8,192-token vocabulary, and a 768-wide SwiGLU block. It has about **10.5 million parameters** and uses float32. Multi-query attention shares one key/value head across the six query heads, and the input embedding matrix is tied to the vocabulary output projection to keep the parameter count near 10 million. The query head dimension is 64, supported by tiled CUDA attention.

Trainable feed-forward projections use noMlp for CUDA forward/backpropagation and Adam updates. The transformer also uses causal attention, RoPE, RMSNorm, and residual connections. Tiled online-softmax attention avoids storing a full sequence-by-sequence score matrix.

## Data

Pretraining wraps the contents of `data.txt` in fixed chat examples so the model learns the `User`/`Assistant` format. Fine-tuning reads ordered user/reply pairs from `tune.txt` using this syntax:

```text
[user]= "prompt", [assistant]="reply"
```

Put one pair per line. Quoted values can contain escaped quotes and `\n`. Fine-tuning uses the same tokenizer as pretraining. The tokenizer and optimizer state are saved with each checkpoint.

The model learns only from these local files; it does not include pretrained external weights. Its answers and generality depend on the size and variety of `data.txt` and `tune.txt`.

## Developer checks

```powershell
.\noGPT.exe --self-test
.\noGPT.exe --test-attention
.\noGPT.exe --test-checkpoint
.\noGPT.exe --test-nomlp
.\noGPT.exe --benchmark-attention
.\noGPT.exe --benchmark-generation checkpoints\nomlp-chat-10m-pretrained
```

The generation benchmark fills the model's context window before measuring 64 generated tokens. It reports the preset's worst-context speed. The attention benchmark is a kernel microbenchmark, not end-to-end chat throughput.
