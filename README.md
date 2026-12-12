# Cortex Z

A general-purpose learning agent written in Rust.

Cortex Z is being built around a reusable learning core. Environments provide observations, accept actions, and return rewards or training signals; the core should not contain hardcoded chess or video-game strategies.

## Current status

- [x] CPU neural-network foundation
- [x] Dense layers and sigmoid activation
- [x] Forward propagation
- [x] Backpropagation with mean-squared-error loss
- [x] Neural core cloning and multi-core output aggregation
- [x] Hidden-layer capacity expansion with initial function preservation\n- [x] 1600x hidden-width expansion demo
- [x] Deterministic initialization without external crates
- [ ] Reinforcement-learning loop
- [x] Shared environment/action interface
- [ ] Checkpoint save/load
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
```

## Core duplication

`Brain` is clonable: a clone copies the architecture, weights, biases, and learning rate. `CoreBank` stores independent copies, can duplicate one core or double the current bank with `duplicate_all()`, and can train a selected core separately with `learn_core()`. `think()` averages the outputs of all cores.

Clones start identical. To make them specialize, train them on different experiences. More copies consume more memory and inference time; duplication alone does not create new knowledge. `Brain::expand_capacity(factor)` widens every hidden layer by the given factor. The demo now uses a factor of **1600** on its single-hidden-layer network, increasing its trainable parameter count from 33 to 51,201 (about 1,552x). The expanded network initially preserves the original function; it has more capacity to learn after training, but this does not automatically make it 1600x more intelligent. It duplicates hidden neurons and splits outgoing weights so the expanded network initially computes the same function, then training can adapt the extra capacity. `parameter_count()` and `layer_sizes()` report the resulting size.

## External desktop control

Cortex Z is designed to operate outside games like a human at the keyboard and mouse. It will use screen capture and visual recognition for observations, then ordinary OS-level input for actions. It will not use game mods, process injection, memory editing, API hooking, anti-cheat bypasses, or hidden persistence.

The control profiles are reference maps for Roblox PC, Minecraft Java Edition, ULTRAKILL, Fortnite PC, Terraria PC, and Counter-Strike 2 (CS2). Roblox mappings follow the official default bindings, but individual Roblox experiences can override most gameplay controls, so Cortex Z must inspect each experience's on-screen help/settings before acting. These profiles are not yet a live screen reader or input driver. Actual control must be explicitly enabled by the user, visibly indicated, and interruptible with an emergency stop. Fortnite support is limited to permitted accessibility workflows and must not automate competitive play or bypass anti-cheat.

List profiles:

```sh
cargo run -- --list-controls
cargo run -- --show-controls roblox-pc
cargo run -- --show-controls minecraft-java
cargo run -- --show-controls ultrakill
cargo run -- --show-controls fortnite-pc\ncargo run -- --show-controls terraria-pc\ncargo run -- --show-controls cs2-pc
```

## Design principle

The learning engine is shared, but each environment needs an adapter that translates its observations and actions into representations the agent can use. Chess and arbitrary video games do not naturally share the same action space.
