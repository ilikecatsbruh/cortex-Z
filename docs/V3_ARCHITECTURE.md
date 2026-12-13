# Cortex Z V3 — 21B Seven-Core Specification

V3 is the proposed successor to V2. This document describes the target architecture; it does not claim that the 21B model has been implemented, trained, or benchmarked. V2 and its branch remain unchanged.

## 1. Capacity

- **Seven neural cores**
- **3.0B parameters per core**
- **21.0B total parameters**
- Parameter counts are stored parameters. Report active parameters per token separately if sparse routing is enabled.
- Each core is an independently testable and checkpointable subsystem. The coordinator and modality bridges must be included in the 21B budget rather than silently added on top.

| Core | Target | Main responsibility |
|---|---:|---|
| Central Reasoning | 3.0B | Integrate evidence and reason across modalities |
| Language | 3.0B | Understand and generate text and dialogue |
| Vision | 3.0B | Learn objects, scenes, actions, spatial relationships and visual changes |
| Audio | 3.0B | Learn speech, sound events, speaker-independent acoustic patterns and temporal audio features |
| World Model | 3.0B | Predict state changes, physical interactions and likely outcomes |
| Planning | 3.0B | Break goals into steps, select actions and evaluate outcomes |
| Ethics / Values Reasoning | 3.0B | Analyze dilemmas, explain value conflicts and evaluate decisions against explicit principles |
| **Total** | **21.0B** | |

The Ethics / Values core is not the sole source of safety. Explicit, auditable policy constraints and permission checks sit outside learned weights. Training data must not be allowed to silently rewrite those constraints.

## 2. Core interaction

1. Modality-specific input adapters turn text, images/video, audio and structured observations into representations.
2. The relevant specialist core processes each representation.
3. A central coordinator exchanges compact representations with the reasoning core and, when needed, other specialist cores.
4. The world model predicts possible outcomes.
5. The planning core proposes actions.
6. The ethics / values reasoning core evaluates relevant harms, consent, fairness and conflicts with the explicit policy layer.
7. A permission gate checks the proposed action. External desktop control remains user-visible, user-authorized and stoppable.
8. Outputs are returned as text, predictions or approved external actions.

Not every input must activate every core. The routing policy should select only the specialists needed for a task, while the central coordinator handles integration.

## 3. Neural architecture

**Backbone direction:** decoder-only Transformer for language/reasoning, with modality-specific encoders/adapters for vision and audio and sequence models for temporal observations.

Proposed Transformer components:
- Token and modality embeddings
- Causal self-attention for autoregressive language
- Grouped-Query Attention (GQA) as a memory-efficient attention candidate
- Rotary Position Embeddings (RoPE)
- RMSNorm
- Residual connections
- SwiGLU feed-forward networks
- Sparse Mixture-of-Experts (MoE) in selected feed-forward blocks
- Learned top-2 routing as the first MoE experiment
- Router load-balancing objective and router-stability regularization
- Shared experts only if benchmarks justify them

MoE experts are sub-networks inside a core, not extra 3B cores. All expert weights count toward that core's 3B budget. Top-2 routing means two routed experts are selected for a token in each MoE layer; it does not mean only 2/8 of the entire model is active, because attention, embeddings, dense layers and other selected cores also contribute. Measure the real active parameter count from the implemented graph.

## 4. Modalities and learning

### Language
- Train a tokenizer and next-token prediction objective.
- Use licensed text, documentation and attributed datasets.
- Stream and preprocess sources with deduplication, quality filters and source/license records.
- Do not treat raw web collection as automatically permitted training data.

### Vision
- Train on authorized image/video data.
- Sample frames at multiple time intervals; preserve timestamps.
- Learn image patches, objects, scenes, actions, spatial relations and temporal change.
- Use image-text contrastive learning and supervised visual tasks where labels are available.

### Audio
- Process waveform audio into learned acoustic representations; do not depend on supplied subtitles.
- Train audio event recognition and speech understanding from authorized audio.
- Learn speech/audio representations with self-supervised objectives; use verified transcripts only as optional labels, not as the sole input.
- Preserve timestamps and alignment with video when paired audiovisual data is available.

### World model and planning
- Learn from sequences of observations, actions and resulting states.
- Predict future observations and action outcomes.
- Train with prediction losses, offline/online reinforcement learning and replay where appropriate.
- Keep game-control adapters external to games; no mods, injection or memory manipulation.

### Ethics / values reasoning
- Train the core to identify stakeholders, possible harms, uncertainty, consent, fairness and competing principles.
- Use carefully reviewed examples and explicit rationales; do not equate frequency in web data with moral correctness.
- Keep policy constraints, user permissions and emergency stops in a separate auditable control layer.

## 5. Training plan

1. Implement and test a small dense Transformer baseline.
2. Build tokenizer, streaming data pipeline, deduplication, license/provenance metadata and packed sequence loader.
3. Implement causal next-token loss, gradient clipping, learning-rate schedule, checkpoint save/resume and evaluation.
4. Train and evaluate each specialist core at small scale before scaling its parameter budget.
5. Introduce MoE and compare against a dense baseline at matched compute.
6. Train cross-core alignment/fusion after specialist representations are useful.
7. Add audiovisual temporal learning, world-model prediction and planning.
8. Run held-out evaluations, safety evaluations and ablations. Report loss, quality, throughput, active parameters, memory and reproducibility.

## 6. QLoRA fine-tuning strategy

**QLoRA is the preferred first parameter-efficient fine-tuning experiment once pretrained V3 core checkpoints exist.** It is not a way to train a randomly initialized 21B model from scratch.

### Base weights and quantization
- Keep the pretrained base weights frozen during adapter fine-tuning.
- Load frozen linear weights in 4-bit NormalFloat (NF4), using block-wise quantization.
- Use double quantization for quantization constants where supported.
- Dequantize weights as needed for computation; use BF16 compute where the hardware supports it.
- Keep numerically sensitive components (for example, normalization and selected output components) in a supported higher precision where required by the implementation.
- Save the quantization configuration and base checkpoint identifier with every adapter.

### LoRA adapters
- Train low-rank updates while the quantized base weights remain frozen.
- Initial experiment: rank r=16 or r=32, alpha 32 or 64, dropout 0.05. These are starting hyperparameters, not fixed truths.
- Candidate language-core target modules: attention query/key/value/output projections and SwiGLU gate/up/down projections.
- For other cores, target the corresponding modality encoder, projection, attention and task-head layers; do not blindly apply language module names to vision/audio architectures.
- Compare adapter target sets and ranks on held-out evaluations. Higher rank increases adapter parameters and optimizer memory.

### Optimizer and memory
- Use a paged 8-bit AdamW implementation when supported by the selected training stack; otherwise use a tested memory-efficient optimizer.
- Gradient checkpointing and micro-batches can reduce activation memory, at the cost of extra compute.
- Use gradient accumulation to reach an effective batch size without requiring a large per-device batch.
- Shard or offload frozen base weights if the selected device cannot hold the quantized checkpoint plus activations and runtime buffers.
- QLoRA reduces trainable-weight and optimizer-state requirements; it does **not** eliminate activation memory, attention/KV memory, quantization metadata or the need to store/load the base model.

### Seven-core adapter policy
- Fine-tune one specialist core at a time initially, with its own named adapter and evaluation suite.
- Keep a shared base checkpoint immutable; store adapters as separate versioned artifacts.
- Later experiment with coordinated multi-core adapters only after independent adapters are stable.
- The coordinator should record which core adapters and versions were active for each run.
- Merge adapters into base weights only as an explicit export step; retain the original quantized base and adapter files.

### What QLoRA does not do
- It does not create missing knowledge without suitable training examples.
- It does not make full 21B pretraining fit into 1 GB of VRAM.
- It does not guarantee that all seven cores fit on one GPU; 4-bit base weights alone are approximately 9.78 GiB for 21B parameters, before metadata, activations, adapters, optimizer states and runtime memory.
- It does not replace evaluation for regressions, hallucinations, modality grounding or safety.

The initial QLoRA benchmark should compare rank 16 vs rank 32, several target-module sets, training throughput, peak VRAM, adapter size and held-out task quality. Record the exact quantization library, compute dtype, optimizer, seeds and hardware.

## 7. Weight storage estimates

Binary GiB, for 21,000,000,000 parameters; weights only:

| Format | Approximate weight storage |
|---|---:|
| FP32 | 78.23 GiB |
| BF16 / FP16 | 39.12 GiB |
| INT8 | 19.56 GiB |
| INT4 | 9.78 GiB |
| INT3 | 7.34 GiB |
| INT2 | 4.89 GiB |
| INT1 | 2.44 GiB |

Quantized figures exclude scales, zero-points, packing, alignment and metadata. INT1 is an experimental research format, not a practical quality or hardware guarantee.

A rough BF16 training estimate with BF16 weights, BF16 gradients and two FP32 AdamW moment arrays is **234.69 GiB** (39.12 + 39.12 + 78.23 + 78.23), before activations, temporary buffers, communication buffers, allocator overhead or FP32 master weights. A FP32 master-weight copy would add another 78.23 GiB. Actual training memory depends on sharding, optimizer implementation, checkpointing, sequence length and batch size.

INT4 inference weights alone are approximately 9.78 GiB, before quantization metadata, KV cache, runtime buffers and the need to keep or load specialist cores. Quantization quality must be measured; it is not a substitute for training.

## 8. Aggressive inference quantization policy

This is a deployment target, not a claim that the current Rust prototype or any checkpoint is already quantized. The repository does not yet contain a complete trained V3 model or a quantized inference backend.

### Mixed-precision target

| Component | Target format | Policy |
|---|---|---|
| Dense Transformer linear weights | INT4 | Group-wise quantization; per-group scales; calibrate on representative text and task data |
| MoE expert matrices | INT3 | Experimental default only after quality validation; retain an INT4 export as the quality fallback |
| Selected MoE experts | INT2 | Research-only ablation; never make this the default without measured quality and stability |
| Embeddings and output head | INT8 | Preserve vocabulary and output quality; compare against INT4 before changing |
| Norms, biases, routers and sensitive small tensors | BF16/FP16 or FP32 | Keep higher precision unless tests show lower precision is safe |
| Activations | INT8 initially | Calibrate ranges; keep accumulation in a supported higher precision |
| KV cache | INT8 initially | Validate long-context perplexity and retrieval before enabling by default |

### Quantization requirements

- Use group-wise weight quantization with recorded group size, scale format, packing layout and zero-point policy. Prefer symmetric quantization for weights unless evaluation supports another choice.
- Calibrate on a held-out, representative mixture of language, code and task examples. Do not calibrate on evaluation answers or training-only examples.
- Compare BF16, uniform INT4, mixed INT4/INT3 and experimental INT2 variants using the same prompts, tokenizer, decoding settings and evaluation set.
- Record perplexity, task accuracy, generation stability, throughput, peak RAM/VRAM, checkpoint size and per-core quality. Report regressions rather than hiding them in an aggregate score.
- Keep an immutable BF16 master checkpoint when one exists. Generate quantized artifacts as reproducible exports; never overwrite the master.
- Store a manifest beside each export containing the base checkpoint hash, core/layer precision map, quantization method, group size, calibration dataset/version, software versions and evaluation results.
- Quantize each specialist core independently, then validate the full seven-core routing path. A core that fails its quality gate falls back to INT4 or BF16.
- INT2 is an experiment, not a promise of usable quality. If it materially harms outputs, reject it.

### Storage estimates

For 21B parameters, idealized weight-only storage before scales, packing and metadata is approximately 9.78 GiB at uniform INT4, 7.34 GiB at uniform INT3 and 4.89 GiB at uniform INT2. The mixed-precision target cannot be assigned one exact size until the implemented model's per-layer parameter counts and precision map are known. KV cache, activations, runtime buffers and specialist-core loading add memory beyond these weight-only figures.

### Implementation status

No quantized V3 checkpoint, quantization kernels, calibration runner or quantized inference path currently exists. The table above is the target policy for future implementation and benchmarking, not an implemented feature.

## 9. Implementation status and open design decisions

The repository currently contains an experimental CPU/f32 Transformer block with causal multi-head attention, RoPE, RMSNorm, residual connections and SwiGLU. It is an architecture building block, not a complete trainable 21B model. The current V3 data collectors stream Wikipedia and Stack Overflow records; a complete tokenizer, multimodal encoders, MoE training system, cross-core coordinator, QLoRA training pipeline and checkpointed 21B configuration are not yet implemented.

The following numeric architecture choices remain open and must be selected by parameter-count scripts and benchmarks rather than guessed:
- hidden width, layer count and attention head / KV head counts per core
- context length and positional scaling
- number and width of experts per MoE layer
- which layers are dense versus MoE
- exact per-core parameter accounting, including embeddings, routers and modality adapters
- optimizer, batch size, sequence packing, training token budget and hardware sharding plan
- QLoRA quantization library, adapter rank/targets, compute dtype and optimizer configuration

No claim of intelligence follows from the parameter target alone. Publish training data provenance, compute, loss curves, held-out task results, safety evaluations and active-parameter counts.
