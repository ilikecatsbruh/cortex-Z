# Cortex Z V3 — 2B Parameter Target

V3 is a new architecture generation. V2 remains unchanged.

## Capacity target

- **Total parameters:** approximately 2.0 billion.
- **Architecture direction:** decoder-only Transformer with sparse Mixture-of-Experts (MoE) feed-forward blocks.
- **Routing:** learned top-2 expert routing as an initial experiment.
- **Shared components:** token/observation embeddings, attention, normalization, residual paths, output heads, and a shared expert where benchmarking supports it.
- **Modalities:** language first; visual observations and action representations through explicit modality adapters.

The 2B target refers to **total stored model parameters**, not parameters activated for each token. With top-2 routing, only selected experts are evaluated for a token, while shared attention and shared components remain active. The active-parameter count must be reported separately and measured from the actual configuration.

## Memory planning

Approximate decimal/binary conversions vary slightly:

| Storage | Approximate size for 2B parameters |
|---|---:|
| BF16 weights | 3.73 GiB |
| BF16 gradients | 3.73 GiB |
| FP32 AdamW first moments | 7.45 GiB |
| FP32 AdamW second moments | 7.45 GiB |
| **Weights + gradients + AdamW moments** | **22.35 GiB** |

This excludes activations, attention/KV buffers, temporary workspaces, allocator fragmentation, and framework/runtime overhead. Full training therefore cannot be assumed to fit in a 16 GiB GPU. Use activation checkpointing, gradient accumulation, optimizer/parameter sharding, or CPU offload only after profiling; these techniques have throughput costs.

For inference, BF16 weights alone are approximately 3.73 GiB, plus KV cache and runtime buffers. Actual memory depends on sequence length, batch size, expert placement, and implementation.

## Non-negotiable engineering rules

1. Do not equate parameter count with intelligence. Report training data, compute, loss curves, and held-out evaluations.
2. Keep V2 intact; V3 evolves on its own branch.
3. Build a small correct Transformer/MoE first, test it, then scale configuration.
4. Track both total parameters and active parameters per token.
5. Measure expert load balance, router entropy, token dropping (if any), and per-expert utilization.
6. Establish a dense Transformer baseline before claiming MoE is better.
7. Do not allocate a 2B model merely to demonstrate its size. Add checkpointing, mixed precision, and memory-aware tensor storage before serious training.

## Proposed staged implementation

1. Decoder-only Transformer: token embeddings, causal attention, RoPE, RMSNorm, residuals, SwiGLU MLP, tied or untied output head.
2. Training foundation: tokenizer, packed sequences, next-token cross-entropy, causal labels, gradient clipping, LR schedule, checkpoint save/resume.
3. Sparse MoE: expert FFNs, top-2 router, load-balancing auxiliary loss, router z-loss, capacity and overflow policy.
4. Evaluation: perplexity on held-out text, generalization tasks, routing utilization, throughput, peak memory, and reproducible seeds.
5. Multimodal adapters only after the language backbone trains reliably.

This document is a target specification, not a claim that the 2B model has already been implemented or trained.
