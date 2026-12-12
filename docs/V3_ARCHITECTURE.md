# Cortex Z V3 — 15B Parameter Target

V3 is a new architecture generation. V2 remains unchanged.

## Capacity target

- **Total parameters:** approximately 15.0 billion.
- **Architecture direction:** decoder-only Transformer with sparse Mixture-of-Experts (MoE) feed-forward blocks.
- **Routing:** learned top-2 expert routing as an initial experiment.
- **Shared components:** token/observation embeddings, attention, normalization, residual paths, output heads, and a shared expert where benchmarking supports it.
- **Modalities:** language first; visual observations and action representations through explicit modality adapters. Audio/video encoders and fusion are staged additions, not assumed to exist yet.

The 15B target refers to **total stored model parameters**, not parameters activated for each token. With top-2 routing, only selected experts are evaluated for a token, while shared attention and shared components remain active. The active-parameter count must be reported separately and measured from the actual configuration. The 15B figure is a design target, not an implemented or trained model.

## Memory planning

Approximate storage for 15B parameters (binary GiB; weights only unless noted):

| Storage | Approximate size |
|---|---:|
| FP32 weights | 55.88 GiB |
| BF16 weights | 27.94 GiB |
| INT8 weights | 13.97 GiB |
| INT4 weights | 6.98 GiB |
| INT3 weights | 5.24 GiB |
| INT2 weights | 3.49 GiB |
| INT1 weights | 1.75 GiB |

Quantized estimates exclude scales, zero-points, packing/alignment, and metadata. INT1 is an experimental research format, not a promise of practical quality or hardware support.

For BF16 weights + BF16 gradients + two FP32 AdamW moment arrays, the rough total is **167.64 GiB** (27.94 + 27.94 + 55.88 + 55.88), before activations, temporary buffers, allocator overhead, and any FP32 master-weight copy. A conventional FP32 master-weight copy adds approximately 55.88 GiB. Full training therefore requires a multi-GPU or offloaded/sharded strategy; a single 16 GiB GPU is not enough.

For inference, BF16 weights alone are approximately 27.94 GiB. INT8 weights are approximately 13.97 GiB and INT4 weights approximately 6.98 GiB before quantization metadata, KV cache, and runtime buffers. INT4 is the initial local-inference target; quality must be evaluated after quantization. INT2/INT1 remain research experiments.

## Non-negotiable engineering rules

1. Do not equate parameter count with intelligence. Report training data, compute, loss curves, and held-out evaluations.
2. Keep V2 intact; V3 evolves on its own branch.
3. Build a small correct Transformer/MoE first, test it, then scale configuration.
4. Track both total parameters and active parameters per token.
5. Measure expert load balance, router entropy, token dropping (if any), and per-expert utilization.
6. Establish a dense Transformer baseline before claiming MoE is better.
7. Do not allocate a 15B model merely to demonstrate its size. Treat quantization as an inference/storage optimization, not a substitute for a sound training plan. Add checkpointing, mixed precision, and memory-aware tensor storage before serious training.

## Proposed staged implementation

1. Decoder-only Transformer: token embeddings, causal attention, RoPE, RMSNorm, residuals, SwiGLU MLP, tied or untied output head.
2. Training foundation: tokenizer, packed sequences, next-token cross-entropy, causal labels, gradient clipping, LR schedule, checkpoint save/resume.
3. Sparse MoE: expert FFNs, top-2 router, load-balancing auxiliary loss, router z-loss, capacity and overflow policy.
4. Evaluation: perplexity on held-out text, generalization tasks, routing utilization, throughput, peak memory, and reproducible seeds.
5. Multimodal adapters only after the language backbone trains reliably.

This document is a target specification, not a claim that the 15B model has already been implemented or trained.
