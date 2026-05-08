# Towards Fast Local Autonomous Agents on AMD NPUs: Up-to-Date Technical Brief

## 1) Project Scope and Current Position

This work investigates practical local LLM inference on AMD laptop NPUs (XDNA/AIE) with a focus on:
- Running safetensors-based models on local hardware
- Avoiding cloud inference cost and privacy tradeoffs
- Supporting agent-style workflows (tool calling, automation)
- Characterizing where NPUs help and where dispatch overhead dominates

Current status:
- End-to-end pipeline is stable for loading, prefill, decode, and generation
- Main bottleneck shifted from correctness to decode-time performance
- Runtime currently uses CPU-favoring fallback for M=1 decode matvec in the main path

## 2) Runtime and Model Specifications

Primary model/runtime snapshot:
- Model family: Qwen3
- Model path used: Qwen3-0.6B
- Hidden size: 1024
- Layers: 28
- Attention heads: 16
- KV heads: 8
- Vocabulary size: 151936
- Runtime language: Python
- Inference entrypoint: qwen_run.py
- NPU backend/orchestration: npu_matmul_backend.py
- Artifact flow support: qwen_npu_artifact_builder.py

Memory snapshot (safetensors path):
- Decoded RAM estimate: ~3.0 GB
- Conservative peak RAM: ~5.2 GB
- Available system RAM at run: ~9.8 GB
- Practical implication: model fits within available memory with headroom

## 3) Key Performance Findings

### Historical profiled findings (architectural insight)

These values capture the main bottleneck trends observed during deeper profiling experiments:
- Strict NPU decode: ~1.6 tok/s
- Forced full-NPU decode/logits path: ~6-7 tok/s
- Hybrid CPU+NPU runtime: ~12-14 tok/s
- CPU prefill (reported): ~117 tok/s
- NPU prefill (M=128 path): ~14 tok/s

Per-token decode latency decomposition (historical profile):
- Matmul kernels: ~54 ms/token
- Full-vocab logits projection: ~16 ms/token
- Other overhead: ~6.9 ms/token
- Total: ~76.9 ms/token (about 13 tok/s)

Interpretation:
- Decode is dominated by low-batch (M=1) kernel dispatch overhead and memory movement.
- Architectural mismatch exists between autoregressive token-by-token workloads and NPU dispatch granularity.

### Current reproducibility snapshot (May 2026)

Measured from qwen_run.py with 24 generated tokens, greedy decode:
- cpu + short prompt: prefill 10.4 tok/s, decode 4.50 tok/s, total 5.7 s
- hybrid-fallback + short prompt: prefill 5.3 tok/s, decode 5.83 tok/s, total 4.9 s
- cpu + long prompt: prefill 85.2 tok/s, decode 11.46 tok/s, total 2.4 s
- hybrid-fallback + long prompt: prefill 89.6 tok/s, decode 8.94 tok/s, total 3.0 s

Important caveat:
- In current mainline path, decode matvec M=1 is intentionally CPU-fallback in the dispatcher logic.
- This should be described explicitly in the paper to avoid over-claiming strict NPU decode throughput in the current branch.

## 4) What Was Optimized in the Backend

Backend-side improvements completed:
- Reused GEMM infrastructure from existing whole-array kernel work
- Added host-side BF16 conversion caching to reduce repeated conversion overhead
- Stabilized B-matrix cache keying (pointer + shape + strides) to prevent aliasing/reuse bugs
- Increased logits chunk cap to reduce fragmentation and improve execution stability
- Benchmarked and rolled back regressions where forced NPU paths reduced throughput

## 5) Main Research Claim Supported by Data

Core claim:
- The system is functionally correct and stable end-to-end.
- The principal remaining bottleneck is architectural (decode granularity and launch overhead), not parser/model correctness.

Why this matters:
- It motivates either fused per-layer NPU kernels, larger-grain decode scheduling, or different runtime partitioning strategies.
- It justifies a hybrid scheduler in production while preserving NPU usage where it is beneficial.

## 6) Future Work Directions

High-priority:
- Fused layer kernels to reduce launch frequency and host round-trips
- Better decode scheduling for M=1-dominant workloads
- Expanded format pipeline toward safetensors -> GGUF -> ONNX -> NPU artifacts
- Agent framework layer (MiniClaw concept) on top of stable local inference runtime
- Cross-vendor deployment strategy (AMD, Intel, Apple NPUs)

## 7) Artifacts Generated for Paper Figures

Data files:
- paper_assets/metrics_for_paper.json
- paper_assets/current_snapshot.csv

Figures:
- paper_assets/fig_decode_tps_modes.png
- paper_assets/fig_prefill_tps_cpu_vs_npu.png
- paper_assets/fig_decode_latency_breakdown_ms.png
- paper_assets/fig_memory_budget_gb.png
- paper_assets/fig_current_snapshot_prefill_decode.png

Figure generation script:
- paper_assets/generate_paper_assets.py

## 8) Suggested Narrative for Results Section

Use two explicit evidence layers:
1. Historical profiling layer (explains architectural bottlenecks and why strict NPU decode underperforms).
2. Current branch reproducibility layer (shows present runtime behavior and measured throughput with fallback path).

This keeps the paper honest, reproducible, and still clearly impactful.
