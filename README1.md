# README1: Current Implementation Documentation

This document covers only the current, active implementation used for local Qwen inference and demoing:

1. qwen_run.py (main runtime)
2. chat_demo.py (interactive demo)
3. npu_matmul_backend.py (NPU dispatch backend)
4. paper_assets (metrics and chart generation)

## 1. Project Purpose

This workspace contains a working local LLM runtime targeting AMD NPU-capable systems with CPU fallback and an interactive chat demo. It also includes a paper asset pipeline for generating metrics and figures.

## 2. Environment and Prerequisites

You should have:

1. Linux environment.
2. AMD XDNA/NPU driver stack installed and working.
3. AMD XRT runtime installed (including Python bindings path at /opt/xilinx/xrt/python).
4. A Python virtual environment already created at .venv.
5. Model files under Qwen3-0.6B.
6. Optional NPU manifest at Qwen3-0.6B/.npu_artifacts/whole_array_manifest.json.

Quick sanity checks:

1. XRT path exists:

   ls /opt/xilinx/xrt/python

2. Python environment is active:

   which python

3. Model directory is present:

   ls Qwen3-0.6B

Activate the project environment:

    source /home/geo/mlir-aie/programming_examples/basic/matrix_multiplication/whole_array/.venv/bin/activate

If using pyxrt-backed NPU paths, run commands with:

    PYTHONPATH=/opt/xilinx/xrt/python

## 3. Quick Start: Chat Demo

Run interactive chat:

    PYTHONPATH=/opt/xilinx/xrt/python /home/geo/mlir-aie/programming_examples/basic/matrix_multiplication/whole_array/.venv/bin/python chat_demo.py --model-path Qwen3-0.6B --npu-manifest Qwen3-0.6B/.npu_artifacts/whole_array_manifest.json --max-new-tokens 30 --temperature 0.3 --top-k 20

In the prompt:

1. Type text and press Enter to generate a response.
2. Use /reset to clear conversation state.
3. Use /exit to quit.

Notes:

1. If the manifest path is missing, runtime falls back to CPU.
2. For stable demos, keep max-new-tokens moderate (around 20 to 50).

## 4. Quick Start: qwen_run.py (Single Prompt CLI)

Basic run:

    PYTHONPATH=/opt/xilinx/xrt/python /home/geo/mlir-aie/programming_examples/basic/matrix_multiplication/whole_array/.venv/bin/python qwen_run.py --model-path Qwen3-0.6B --prompt "Explain local NPU inference." --max-tokens 24 --temperature 0 --top-k 1

Run with manifest dispatcher:

    PYTHONPATH=/opt/xilinx/xrt/python /home/geo/mlir-aie/programming_examples/basic/matrix_multiplication/whole_array/.venv/bin/python qwen_run.py --model-path Qwen3-0.6B --npu-manifest Qwen3-0.6B/.npu_artifacts/whole_array_manifest.json --prompt "Explain local NPU inference." --max-tokens 24 --temperature 0 --top-k 1

Important CLI switches in qwen_run.py:

1. --model-path: local model directory.
2. --prompt: input prompt.
3. --max-tokens: output token count.
4. --temperature, --top-k, --top-p: sampling controls.
5. --npu-manifest: shape-dispatch backend manifest.
6. --npu-min-batch: threshold for NPU matmul dispatch selection.
7. --npu-build-artifacts and --npu-artifact-dir: auto-generate artifacts.
8. --force-load: bypass RAM safety check.

## 5. Generate Research Figures and Metrics

Generate the paper asset bundle:

    /home/geo/mlir-aie/programming_examples/basic/matrix_multiplication/whole_array/.venv/bin/python paper_assets/generate_paper_assets.py

Outputs are written to paper_assets and include:

1. Structured metrics (JSON and CSV).
2. Throughput and latency comparison figures (PNG).
3. A concise technical brief for paper drafting.

## 6. Runtime Modes (Current Path)

The active runtime behavior is:

1. CPU-only mode when no manifest is provided or manifest is missing.
2. NPU-dispatch mode when --npu-manifest is provided and valid.
3. Hybrid behavior for some decode-time operations depending on backend dispatch logic and shape thresholds.

For reproducible measurements, use deterministic generation settings:

   --temperature 0 --top-k 1

## 7. Testing and Validation

Lit tests are in tests and validate makefile-driven configurations.

Typical checks:

1. Run selected lit tests for variants you use most.
2. Run qwen_run.py with deterministic settings (temperature 0, top-k 1) for reproducibility.
3. Run chat_demo.py interactively for demo readiness.

## 8. Relevant Files (Current Implementation Only)

### Core Runtime

1. qwen_run.py
   Main inference runtime (model load, prefill, decode, generation, backend selection).

2. chat_demo.py
   Interactive chat interface built on runtime components.

3. npu_matmul_backend.py
   NPU/CPU dispatch backend logic used by runtime matmul and matvec paths.

### Optional Utility

1. demo_inference.sh
   Helper script for demo-style invocation.

### Model Directory

1. Qwen3-0.6B
   Local model artifacts (including config and weights).

### Reporting and Paper Assets

1. paper_assets
   Metrics JSON/CSV, generated figures, and paper brief used for reporting.

## 9. Known Runtime Caveats

1. Some decode paths intentionally use CPU fallback for M=1 matvec due to launch overhead tradeoffs.
2. Strict NPU decode and forced-NPU experiments may require dedicated branches/config changes for exact replication.
3. Model quality is highly sensitive to prompt format and sampling settings.
4. NPU artifact and manifest completeness determines which shapes dispatch to NPU.

## 10. Recommended GitHub Upload Set

If you are creating a clean presentation/research upload folder for the current implementation, include:

1. README1.md
2. qwen_run.py
3. chat_demo.py
4. npu_matmul_backend.py
5. demo_inference.sh
6. Qwen3-0.6B
7. paper_assets

This list intentionally excludes older implementation docs and legacy experimental files.