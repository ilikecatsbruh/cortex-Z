# Cortex Z V4 — CUDA-first rewrite

V4 is a new implementation line on branch `cortex-z-v4`. V3 remains intact as the historical CPU/native baseline.

## Design target

A dense, decoder-only Transformer with:
- Grouped-query causal attention (GQA)
- Rotary positional embeddings (RoPE)
- RMSNorm
- SwiGLU feed-forward blocks
- Tied token embeddings by default
- BF16/FP16 compute, with FP32 accumulation where required
- AdamW training, with a later blockwise 8-bit optimizer-state implementation
- Quantized inference formats as a post-training export path

The reference configuration in `ModelConfig::reference_150b()` calculates to **148,984,049,664 parameters** using the documented parameter-count formula. It is an architecture target only; no 150B weights or trained model are included.

## CUDA backend

V4 uses `cudarc 0.19.10` behind the optional Cargo feature `cuda`. The first backend milestone:
- Opens a CUDA device through the driver API.
- Reports device name, compute capability, total and free VRAM.
- Compiles a fused FP32 SwiGLU activation kernel at runtime through NVRTC.
- Runs a correctness smoke test and copies the result back.

Build/run on a machine with a supported NVIDIA driver and CUDA runtime libraries:

```powershell
cargo run --release --features cuda -- --v4-cuda-smoke
```

Print the reference architecture without CUDA:

```powershell
cargo run --release -- --v4-model-info
```

The `cuda` feature is optional so CPU-only development and CI can still compile. V4 does not yet contain a complete Transformer forward/backward pass, optimizer, distributed training, or 150B training capability. Those are subsequent implementation milestones.

## Implementation order

1. CUDA device/memory/runtime layer and kernel correctness tests.
2. Tensor abstraction with explicit dtype, shape, strides, and device ownership.
3. Fused RMSNorm, RoPE, attention, SwiGLU, and projection kernels.
4. cuBLAS-backed GEMM and BF16/FP32 accumulation.
5. Decoder block forward pass and numerical parity tests against a CPU reference.
6. Autograd/backward kernels, gradient accumulation, and AdamW.
7. Checkpointing, quantization, and ComputeMesh distributed execution.
8. Small-GPU pilot and measured scaling before any large training allocation.

## Hardware note

`cudarc` is NVIDIA CUDA-specific. The user's Radeon RX 9060 XT cannot run this CUDA backend; it remains useful for other ROCm-compatible projects, but V4 CUDA training requires NVIDIA GPUs. CPU-only config/tests remain available without enabling the feature.
