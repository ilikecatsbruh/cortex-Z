# Cortex Z

A general-purpose learning agent written in Rust.

Cortex Z is being built around a reusable learning core. Environments provide observations, accept actions, and return rewards or training signals; the core should not contain hardcoded chess or video-game strategies.

## Current status

- [x] CPU neural-network foundation
- [x] SwiGLU-gated hidden layers (SiLU gate × linear value path)
- [x] Configurable sigmoid or linear output head
- [x] Forward propagation
- [x] Backpropagation through both SwiGLU projections with mean-squared-error loss
- [x] AdamW optimizer with persistent first/second moments and decoupled weight decay
- [x] Neural core cloning and multi-core output aggregation
- [x] Hidden-layer capacity expansion with initial function preservation (including SwiGLU branches)
- [x] 3200x hidden-width expansion demo
- [x] 10-million, 60-million, 100-million, 200-million, 500-million, and 1-billion-parameter SwiGLU neural-core demos
- [x] Experience replay and epsilon-greedy Q-learning baseline
- [x] Linear Q-value output head for signed rewards
- [x] Deterministic initialization without external crates
- [x] Basic replay-based Q-learning loop
- [x] Shared environment/action interface
- [x] Reversible UTF-8 byte tokenizer (256 byte IDs + BOS/EOS)
- [x] Streaming JSONL-to-binary token corpus converter and sequential reader
- [x] Experimental native next-token training baseline (context-averaged embedding LM)
- [x] Native baseline checkpoint save/load and greedy generation
- [ ] Trainable decoder-only Transformer with attention backpropagation
- [ ] Chess adapter
- [x] Initial external keyboard/mouse control profiles

## Run

Start Ollama and download a chat model, then run Cortex Z:

```sh
ollama pull qwen2.5:7b
cargo run --release
```

Cortex Z opens an interactive text conversation and saves recent user/assistant messages in `cortex_memory.json`, so they are restored on the next launch. Its default conversation-context budget is **20 MiB of serialized message data**; when the budget is reached, the oldest messages are removed first. A separate 40-message ceiling also prevents excessive tiny-message history. Set `CORTEX_CONTEXT_MB` to change the budget (for example, `40` for 40 MiB), and `CORTEX_MEMORY_FILE` to choose another memory-file path. Type `/clear` to erase saved history or `/exit` to quit. The chat backend is local Ollama; Cortex Z is the chat client and conversation manager, not a trained language model yet.

**Important:** 20 MiB is a storage/request-payload limit, not a guaranteed 20 MiB of model attention. Ollama models have their own token-based context window (`num_ctx`), which must be large enough for the conversation. The tokenizer and model architecture determine how much text actually fits.

Choose another installed model with `CORTEX_MODEL` or change the server with `CORTEX_OLLAMA_URL`. For example, in PowerShell:

```powershell
$env:CORTEX_MODEL = "your-model-name"
cargo run --release
```

Run the neural-network and capacity-expansion demo with:

```sh
cargo run --release -- --demo

# ~10-million-parameter SwiGLU core
cargo run --release -- --big-brain-demo

# ~60-million-parameter SwiGLU core
cargo run --release -- --brain-30m-demo

# ~100-million-parameter SwiGLU core
cargo run --release -- --brain-50m-demo

# 200-million-parameter SwiGLU core
cargo run --release -- --brain-100m-demo

# 500-million-parameter SwiGLU + AdamW core
cargo run --release -- --brain-500m-demo

# 1-billion-parameter SwiGLU + AdamW core (requires roughly 11.2 GiB for weights + moments)
cargo run --release -- --brain-1b-demo

# Tiny Q-learning example
cargo run --release -- --rl-demo
```


## Native training — experimental first milestone

The V3 branch now includes a small, trainable native next-token baseline in `src/v3/language/train.rs`. It uses a byte vocabulary, trainable token embeddings, a context-averaged hidden representation, a vocabulary projection, cross-entropy loss and AdamW updates. It can save/load a CZLM checkpoint and generate greedily without Ollama.

This is deliberately **not** the planned Transformer: it has no self-attention, RoPE, SwiGLU blocks, MoE, GPU backend, minibatching or advanced sampling. It is a first end-to-end training path to validate corpus → gradients → weights → checkpoint → generation. The byte tokenizer is also inefficient for natural language.

Example (PowerShell or shell):

```sh
# Convert JSONL records with a "text" field into the CZTK token stream
cargo run --release -- --tokenize-corpus data/wikipedia-en.jsonl data/wikipedia-en.cztk

# Train a small baseline: corpus, checkpoint, epochs, embedding dimension, context length, max updates
cargo run --release -- --train-native data/wikipedia-en.cztk data/cortex-v3.czlm 1 64 32 10000

# Generate 80 greedy tokens from a prompt
cargo run --release -- --generate-native data/cortex-v3.czlm "Hello Cortex" 80
```

Set max updates to `0` to process the full corpus for the requested number of epochs. Start with a small corpus and a modest update limit. Checkpoints contain model weights and dimensions; optimizer state is currently reset when a checkpoint is loaded, so this first version does not yet support exact training resume. Generation is greedy and can be repetitive.

## Native language engine — first milestone

V3 now has its own byte-level tokenizer and a streaming token-corpus format. This is the first native language-model component; it does **not** generate intelligent replies yet. The interactive chat still uses Ollama until Cortex has a trained autoregressive model and sampler.

The tokenizer maps each UTF-8 byte to token IDs 0–255, with 256 reserved for BOS and 257 for EOS. This is intentionally a simple, reversible baseline. It is not BPE and is less compact than a learned subword tokenizer.

The Wikipedia and Stack Overflow collectors produce JSONL records with a `text` field. Convert either dataset (or a JSONL file with the same field) into Cortex's streaming CZTK binary format:

```sh
cargo run --release -- --tokenize-corpus data/wikipedia-en.jsonl data/wikipedia-en.cztk
cargo run --release -- --tokenize-corpus data/stackoverflow.jsonl data/stackoverflow.cztk
```

The converter reads one JSONL record at a time, writes a small header followed by little-endian 16-bit token IDs, and reports document/token counts. It does not load a multi-gigabyte source corpus into memory. The CZTK reader can retrieve bounded token sequences for a future training loop.

**What is still missing:** a trainable autoregressive model, next-token loss/backpropagation, optimizer integration, checkpoint save/load, and native sampling/chat. Until those land, do not describe Cortex as independently conversational.

## Core duplication

`Brain` is clonable: a clone copies the architecture, weights, biases, and learning rate. `CoreBank` stores independent copies, can duplicate one core or double the current bank with `duplicate_all()`, and can train a selected core separately with `learn_core()`. `think()` averages the outputs of all cores.

Clones start identical. To make them specialize, train them on different experiences. More copies consume more memory and inference time; duplication alone does not create new knowledge. `Brain::expand_capacity(factor)` widens every hidden layer by the given factor. The standard demo uses a factor of **3200** on its single-hidden-layer network, increasing its trainable parameter count from 33 to 102,401 (about 3,103x). The expanded network initially preserves the original function; it has more capacity to learn after training, but this does not automatically make it more intelligent. It duplicates hidden neurons and splits outgoing weights so the expanded network initially computes the same function, then training can adapt the extra capacity.

The large-core demos initialize these architectures and run one inference:
- `--big-brain-demo`: `[2, 2240, 2240, 1]` — **10,055,361 parameters**.
- `--brain-30m-demo`: `[2, 4000, 7500, 1]` — **60,046,501 parameters**.
- `--brain-50m-demo`: `[2, 5000, 10000, 1]` — **100,060,001 parameters**.
- `--brain-100m-demo`: `[2, 10000, 10000, 1]` — **200,090,001 parameters**.
- `--brain-500m-demo`: `[2, 15811, 15811, 1]` — **500,117,742 parameters** (about **1.86 GiB** of f32 weights).
- `--brain-1b-demo`: `[2, 22361, 22361, 1]` — **1,000,229,892 parameters** (about **3.73 GiB** of f32 weights).

Every network keeps AdamW's first- and second-moment buffers alongside its weights. The 500M demo therefore needs about **5.59 GiB**, while the 1B demo needs about **11.18 GiB**, for weights plus optimizer state alone, before allocator overhead and temporary activations. Both initialize randomly and run inference; neither is a trained model. The optimizer uses β₁=0.9, β₂=0.999, ε=1e-8, and decoupled weight decay of 0.01; biases are not weight-decayed. This CPU implementation does not use the GPU yet.

## Optimizer

Training uses AdamW with persistent first- and second-moment estimates. The default configuration uses β₁=0.9, β₂=0.999, ε=1e-8, and decoupled weight decay 0.01 on weight matrices (not biases). The moment buffers are reset when the network topology changes through capacity expansion. Cloning a Brain also clones its optimizer state.

## Reinforcement learning

The first reinforcement-learning baseline is in `src/rl.rs`. `QAgent` provides epsilon-greedy action selection, a bounded replay buffer, minibatch experience replay, one-step temporal-difference targets, and a periodically synchronized target network. Environments send transitions with `remember()`, then call `learn_from_replay()`.

Run its small contextual-action demonstration:

```sh
cargo run --release -- --rl-demo
```

This is an educational CPU baseline, not a production-grade deep-Q network. QAgent now uses a linear output head, so Q-values can represent negative rewards and values above 1. The demo is a tiny synthetic task, not evidence that Cortex Z can already master games.

## External desktop control

Cortex Z is designed to operate outside games like a human at the keyboard and mouse. It will use screen capture and visual recognition for observations, then ordinary OS-level input for actions. It will not use game mods, process injection, memory editing, API hooking, anti-cheat bypasses, or hidden persistence.

The control profiles are reference maps for Roblox PC, Minecraft Java Edition, ULTRAKILL, Fortnite PC, Terraria PC, and Counter-Strike 2 (CS2). Roblox mappings follow the official default bindings, but individual Roblox experiences can override most gameplay controls, so Cortex Z must inspect each experience's on-screen help/settings before acting. These profiles are not yet a live screen reader or input driver. Actual control must be explicitly enabled by the user, visibly indicated, and interruptible with an emergency stop. Fortnite support is limited to permitted accessibility workflows and must not automate competitive play or bypass anti-cheat.

List profiles:

```sh
cargo run -- --list-controls
cargo run -- --show-controls roblox-pc
cargo run -- --show-controls minecraft-java
cargo run -- --show-controls ultrakill
cargo run -- --show-controls fortnite-pc
cargo run -- --show-controls terraria-pc
cargo run -- --show-controls cs2-pc
```

## Design principle

The learning engine is shared, but each environment needs an adapter that translates its observations and actions into representations the agent can use. Chess and arbitrary video games do not naturally share the same action space.
