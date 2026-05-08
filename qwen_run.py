#!/usr/bin/env python3
"""
Config-driven Qwen3.5 text generation (numpy + safetensors + Hugging Face tokenizer).

What this script supports:
- Any Hugging Face Qwen3.5 model id (for example Qwen/Qwen3.5-0.8B, Qwen/Qwen3.5-4B)
- Automatic snapshot download and local caching
- Single-file and sharded safetensors checkpoints
- Real text generation with architecture inferred from config.json

Examples:
    python qwen_run.py --model-id Qwen/Qwen3.5-0.8B --prompt "Machine learning is"
    python qwen_run.py --model-id Qwen/Qwen3.5-4B --prompt "The future of AI is" --max-tokens 32
    python qwen_run.py --model-id Qwen/Qwen3.5-4B --download-only
"""

import argparse
import struct
import glob
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors import safe_open

from npu_matmul_backend import (WholeArrayNpuConfig, WholeArrayNpuDispatcher, WholeArrayNpuMatmul,
                                PyXrtNpuDispatcher, PyXrtNpuMatmul, make_npu_dispatcher)
from qwen_npu_artifact_builder import QwenNpuArtifactBuilder, QwenNpuBuildConfig

RMS_EPS = 1e-6
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"
GGUF_LOGITS_CHUNK_ROWS = 4096
GGUF_CACHE_MAX_BYTES = 8 * 1024 * 1024
MAX_NPU_LOGITS_CHUNK = 6144

POPULAR_QWEN35_MODELS = [
    "Qwen/Qwen3.5-0.6B",
    "Qwen/Qwen3.5-0.8B",
    "Qwen/Qwen3.5-1.7B",
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3.5-7B",
    "Qwen/Qwen3.5-14B",
    "Qwen/Qwen3.5-32B",
]

ROADMAP_TEXT = """
Roadmap: Unified Model Runtime

Phase A (now): Qwen3.5 family
- Config-driven model loading
- Pluggable checkpoint loader (single/sharded safetensors)
- Hybrid linear/full attention execution

Phase B: Other text LLM architectures
- Add architecture registry: llama, mistral, gemma, phi, qwen2
- Standardized interface:
  - from_config(config)
  - init_state(max_seq)
  - forward_token(token_id)

Phase C: Multi-modal models
- Vision encoder module registry
- Image preprocessor abstraction
- Text+vision generation path

Phase D: Generic AI runtime
- Task abstraction: text-generation, chat, embeddings, vision-caption, diffusion
- Backend abstraction: numpy, torch, xrt, onnx, triton
- Model package manifest with compatibility metadata
""".strip()


def rms_norm(x, w, eps=RMS_EPS, add_one=False):
    """RMSNorm: (x / rms) * w or (x / rms) * (1 + w)."""
    rms = np.sqrt(np.mean(x * x) + eps)
    scale = (1.0 + w) if add_one else w
    return (x / rms) * scale


def silu(x):
    x = np.asarray(x, dtype=np.float32)
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def matvec(x, w, matmul_backend=None):
    if matmul_backend is None:
        return x @ w.T
    return matmul_backend.matvec(x, w.T)


def matmul(X, w, matmul_backend=None):
    """Batch GEMM: X @ w.T  (X is [M, K], w is [N, K])."""
    if matmul_backend is None:
        return X @ w.T
    return matmul_backend.matmul(X, w.T)


def matvec_chunked(x, w, chunk_size, matmul_backend=None):
    if matmul_backend is None or w.shape[0] <= chunk_size:
        return matvec(x, w, matmul_backend)
    parts = []
    for start in range(0, w.shape[0], chunk_size):
        stop = min(start + chunk_size, w.shape[0])
        chunk = w[start:stop]
        if chunk.shape[0] < chunk_size:
            padded = np.zeros((chunk_size, chunk.shape[1]), dtype=np.float32)
            padded[: chunk.shape[0], :] = chunk
            chunk = padded
            parts.append(matmul_backend.matvec(x, chunk.T)[: stop - start])
        else:
            parts.append(matmul_backend.matvec(x, chunk.T))
    return np.concatenate(parts, axis=0)


def backend_matvec_is_cpu(matmul_backend):
    return bool(getattr(matmul_backend, "matvec_uses_cpu", False))


def batch_rms_norm(X, w, eps=RMS_EPS, add_one=False):
    """X: [seq, hidden], w: [hidden].  Returns [seq, hidden]."""
    rms = np.sqrt(np.mean(X * X, axis=-1, keepdims=True) + eps)
    scale = (1.0 + w) if add_one else w
    return (X / rms) * scale


def apply_rope_batch(heads, positions, cos, sin):
    """heads: [seq, n_heads, head_dim], positions: [seq].  Returns [seq, n_heads, head_dim]."""
    rot_dim = cos.shape[1] * 2
    h_rot = heads[:, :, :rot_dim]
    h_pass = heads[:, :, rot_dim:]
    c = cos[positions][:, np.newaxis, :]  # [seq, 1, rot_dim//2]
    s = sin[positions][:, np.newaxis, :]
    x1 = h_rot[:, :, ::2]
    x2 = h_rot[:, :, 1::2]
    h_new = np.stack([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1).reshape(h_rot.shape)
    return np.concatenate([h_new, h_pass], axis=-1)


def softplus(x, threshold=20.0):
    return np.where(x > threshold, x, np.log1p(np.exp(x)))


def l2norm_vec(x, eps=1e-6):
    return x / (np.linalg.norm(x) + eps)


def apply_rope(heads, pos, cos, sin):
    """heads: [n_heads, head_dim], pos: int"""
    rot_dim = cos.shape[1] * 2
    h_rot = heads[:, :rot_dim]
    h_pass = heads[:, rot_dim:]
    c = cos[pos]
    s = sin[pos]
    x1 = h_rot[:, ::2]
    x2 = h_rot[:, 1::2]
    h_new = np.stack([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1).reshape(h_rot.shape)
    return np.concatenate([h_new, h_pass], axis=-1)


def build_rope_cache(max_seq, head_dim, theta, partial_factor):
    rot_dim = int(head_dim * partial_factor)
    positions = np.arange(max_seq, dtype=np.float32)
    freqs = 1.0 / (theta ** (np.arange(0, rot_dim, 2, dtype=np.float32) / rot_dim))
    angles = np.outer(positions, freqs)
    return np.cos(angles), np.sin(angles)


# ──────────────────────────────────────────────────────────────────────────────
# Memory utilities
# ──────────────────────────────────────────────────────────────────────────────

def _get_available_ram_bytes():
    """Return available RAM in bytes, or None if it cannot be determined."""
    try:
        with open('/proc/meminfo', 'r') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    try:
        import psutil  # optional fallback
        return psutil.virtual_memory().available
    except ImportError:
        return None


def _estimate_safetensors_memory(model_dir):
    """Estimate float32 RAM for loading safetensors (BF16→F32 ≈ 2× file size)."""
    total = sum(
        os.path.getsize(os.path.join(model_dir, f))
        for f in os.listdir(model_dir)
        if f.endswith('.safetensors')
    )
    return total * 2


def _estimate_gguf_memory(gguf_path):
    """Estimate runtime RAM for streaming GGUF execution (without full model dequant cache)."""
    reader = GGUFReader(gguf_path)
    try:
        max_tensor_bytes = 0
        emb_shape = None
        for name, (_ggml_type, dims, _offset) in reader._tensor_info.items():
            shape = [int(d) for d in reversed(dims)]
            n_elements = 1
            for d in shape:
                n_elements *= d
            if name == "token_embd.weight" and len(shape) == 2:
                emb_shape = shape
                continue
            max_tensor_bytes = max(max_tensor_bytes, n_elements * np.dtype(np.float32).itemsize)

        logits_chunk_bytes = 0
        if emb_shape is not None:
            vocab, hidden = emb_shape
            logits_chunk_bytes = min(vocab, GGUF_LOGITS_CHUNK_ROWS) * hidden * np.dtype(np.float32).itemsize

        # Add fixed headroom for activations/state/temporary arrays.
        return max(max_tensor_bytes, logits_chunk_bytes) + (512 * 1024 * 1024)
    finally:
        reader.close()


def _estimate_gguf_quantized_memory(gguf_path):
    """Lower bound if weights stayed in their on-disk quantized form."""
    return os.path.getsize(gguf_path)


def _estimate_peak_ram_bytes(decoded_model_bytes):
    """Conservative peak-RAM estimate for decoded weights plus runtime workspace."""
    workspace = max(int(decoded_model_bytes * 0.25), 2 * 1024 ** 3)
    return decoded_model_bytes + workspace


def check_model_memory(estimated_bytes, label="model", force_load=False):
    """Fail early when a model is unlikely to fit safely in RAM."""
    def _gb(b):
        return f"{b / 1e9:.1f} GB"

    peak_bytes = _estimate_peak_ram_bytes(estimated_bytes)
    print(f"[Memory] {label} decoded RAM estimate: ~{_gb(estimated_bytes)}")
    print(f"[Memory] {label} conservative peak RAM: ~{_gb(peak_bytes)}")

    available = _get_available_ram_bytes()
    if available is not None:
        print(f"[Memory] Available RAM: {_gb(available)}")
        if peak_bytes > available:
            message = (
                f"[Memory] Refusing to run: estimated peak RAM is ~{_gb(peak_bytes)} "
                f"but only ~{_gb(available)} is currently available."
            )
            if force_load:
                print(f"{message} Continuing because --force-load was provided.")
            else:
                print(message)
                print("[Memory] Use a smaller model, a more compressed GGUF, or rerun with --force-load to override.")
                raise SystemExit(2)
    else:
        print("[Memory] Could not determine available RAM.")
        if not force_load:
            print("[Memory] Continuing without a hard RAM check because no memory metric is available.")


def check_gguf_memory(gguf_path, force_load=False):
    """Report GGUF file size vs streaming runtime RAM and fail on the runtime estimate."""
    quantized_bytes = _estimate_gguf_quantized_memory(gguf_path)
    decoded_bytes = _estimate_gguf_memory(gguf_path)

    def _gb(b):
        return f"{b / 1e9:.1f} GB"

    print(f"[Memory] GGUF file size (quantized): ~{_gb(quantized_bytes)}")
    print(
        "[Memory] Low-RAM GGUF mode streams quantized tensors and dequantizes only working chunks, "
        f"so estimated runtime working set is ~{_gb(decoded_bytes)} before safety headroom."
    )
    check_model_memory(decoded_bytes, "GGUF model", force_load=force_load)

@dataclass
class Qwen35Config:
    model_id: str
    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    layer_types: list
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rope_theta: float
    partial_rotary_factor: float
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    layers_prefix: str
    embed_key: str
    norm_key: str
    lm_head_key: str
    attention_variant: str

    @property
    def linear_key_dim(self):
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def linear_value_dim(self):
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def linear_qkv_dim(self):
        return self.linear_key_dim + self.linear_key_dim + self.linear_value_dim


@dataclass
class Qwen3LayerWeights:
    ln1_w: np.ndarray
    qkv_w: np.ndarray
    o_w: np.ndarray
    q_norm_w: np.ndarray
    k_norm_w: np.ndarray
    ln2_w: np.ndarray
    gate_up_w: np.ndarray
    down_w: np.ndarray
    n_q: int
    n_kv: int
    hd: int
    kv_expand: int


def layer_prefix(cfg, layer_idx):
    return f"{cfg.layers_prefix}.{layer_idx}"


class ShardedWeights:
    """Lazy sharded safetensors loader with key -> shard mapping."""

    def __init__(self, model_dir):
        self.model_dir = model_dir
        self._tensor_cache = {}
        self._concat_cache = {}
        self._open_files = {}
        self._weight_map = {}
        self._has_index = False

        index_files = glob.glob(os.path.join(model_dir, "*.safetensors.index.json"))
        if index_files:
            self._has_index = True
            with open(index_files[0], "r", encoding="utf-8") as f:
                idx = json.load(f)
            self._weight_map = dict(idx.get("weight_map", {}))
            if not self._weight_map:
                raise RuntimeError(f"Index file has no weight_map: {index_files[0]}")
            self._all_shards = sorted({v for v in self._weight_map.values()})
        else:
            shards = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
            if not shards:
                raise RuntimeError(f"No .safetensors files found in {model_dir}")
            self._all_shards = [os.path.basename(s) for s in shards]

        print(f"[Weights] Found {len(self._all_shards)} safetensors shard(s).")

    def _open(self, shard_name):
        if shard_name not in self._open_files:
            path = os.path.join(self.model_dir, shard_name)
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing shard: {path}")
            self._open_files[shard_name] = safe_open(path, framework="pt", device="cpu")
        return self._open_files[shard_name]

    def _resolve_shard_for_key(self, key):
        if self._has_index:
            if key not in self._weight_map:
                raise KeyError(f"Tensor key not found in weight_map: {key}")
            return self._weight_map[key]

        for shard in self._all_shards:
            f = self._open(shard)
            if key in list(f.keys()):
                self._weight_map[key] = shard
                return shard
        raise KeyError(f"Tensor key not found in any shard: {key}")

    def get(self, key):
        if key in self._tensor_cache:
            return self._tensor_cache[key]
        shard = self._resolve_shard_for_key(key)
        t = self._open(shard).get_tensor(key)
        arr = t.to(dtype=getattr(__import__("torch"), "float32")).numpy()
        self._tensor_cache[key] = arr
        return arr

    def get_bf16(self, key: str) -> np.ndarray:
        """Return weight as contiguous float32 array backed by bf16 pre-conversion cache.

        For large weight matrices queried repeatedly (every token), pre-converting
        from f32 to bf16 once avoids redundant conversion inside the NPU backend.
        The returned array is float32 but was reconstructed from bf16 so it has
        the same precision as the NPU expects.
        """
        if not hasattr(self, '_bf16_cache'):
            self._bf16_cache: dict[str, np.ndarray] = {}
        if key not in self._bf16_cache:
            arr = self.get(key)
            # Round-trip through bf16 so precision matches what the NPU computes with
            u16 = (arr.view(np.uint32) >> 16).astype(np.uint16)
            self._bf16_cache[key] = (u16.astype(np.uint32) << 16).view(np.float32)
        return self._bf16_cache[key]

    def get_concat(self, keys: list[str], cache_key: str) -> np.ndarray:
        if cache_key not in self._concat_cache:
            self._concat_cache[cache_key] = np.concatenate([self.get(k) for k in keys], axis=0)
        return self._concat_cache[cache_key]

    def get_embedding_row(self, token_id: int, key: str = "model.language_model.embed_tokens.weight") -> np.ndarray:
        E = self.get(key)
        return E[token_id].astype(np.float32, copy=False)

    def compute_logits(self, x: np.ndarray, key: str = "model.language_model.embed_tokens.weight") -> np.ndarray:
        E = self.get(key)
        return x @ E.T


# ──────────────────────────────────────────────────────────────────────────────
# GGUF reader (handles F32, F16, BF16, Q8_0 quantisation)
# ──────────────────────────────────────────────────────────────────────────────

_GGUF_MAGIC     = b'GGUF'
_GGUF_ALIGNMENT = 32

# GGUFValueType read formats (struct codes)
_GGUF_VT_STRUCT = {
    0: '<B', 1: '<b', 2: '<H', 3: '<h',
    4: '<I', 5: '<i', 6: '<f',
    10: '<Q', 11: '<q', 12: '<d',
}


class GGUFReader:
    """Read-only parser for GGUF v2/v3 binary files (little-endian)."""

    def __init__(self, path: str):
        self.path = path
        self.metadata: dict = {}
        self._tensor_info: dict = {}   # name → (ggml_type, dims, byte_offset_from_data_start)
        self._data_start: int = 0
        with open(path, 'rb') as f:
            self._parse(f)
        # Keep a persistent handle for random-access tensor reads
        self._fh = open(path, 'rb')

    # ── primitive readers (operate on a passed-in file handle) ────────────────
    @staticmethod
    def _ru32(f): return struct.unpack('<I', f.read(4))[0]
    @staticmethod
    def _ru64(f): return struct.unpack('<Q', f.read(8))[0]

    @classmethod
    def _rstr(cls, f):
        n = cls._ru64(f)
        return f.read(n).decode('utf-8', errors='replace')

    @classmethod
    def _rval(cls, f, vtype: int):
        if vtype in _GGUF_VT_STRUCT:
            fmt = _GGUF_VT_STRUCT[vtype]
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
        if vtype == 7:   # bool
            return bool(struct.unpack('<B', f.read(1))[0])
        if vtype == 8:   # string
            return cls._rstr(f)
        if vtype == 9:   # array
            item_type = cls._ru32(f)
            count     = cls._ru64(f)
            return [cls._rval(f, item_type) for _ in range(count)]
        raise ValueError(f"Unknown GGUF value type: {vtype}")

    # ── header parsing ─────────────────────────────────────────────────────────
    def _parse(self, f):
        magic = f.read(4)
        if magic != _GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file (magic={magic!r})")
        version = self._ru32(f)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version}")

        n_tensors = self._ru64(f)
        n_kv      = self._ru64(f)

        for _ in range(n_kv):
            key   = self._rstr(f)
            vtype = self._ru32(f)
            self.metadata[key] = self._rval(f, vtype)

        infos = []
        for _ in range(n_tensors):
            name      = self._rstr(f)
            n_dims    = self._ru32(f)
            dims      = [self._ru64(f) for _ in range(n_dims)]
            ggml_type = self._ru32(f)
            offset    = self._ru64(f)
            infos.append((name, dims, ggml_type, offset))

        # data section starts at next alignment boundary
        pos = f.tell()
        self._data_start = ((pos + _GGUF_ALIGNMENT - 1) // _GGUF_ALIGNMENT) * _GGUF_ALIGNMENT

        for name, dims, ggml_type, offset in infos:
            self._tensor_info[name] = (ggml_type, dims, offset)

        print(f"[GGUF] Parsed {n_tensors} tensors, {len(self.metadata)} metadata entries.")

    def tensor_names(self):
        return list(self._tensor_info.keys())

    # ── tensor loading ─────────────────────────────────────────────────────────
    def get_tensor(self, name: str) -> np.ndarray:
        if name not in self._tensor_info:
            available = sorted(self._tensor_info)[:8]
            raise KeyError(f"Tensor {name!r} not in GGUF. First 8 names: {available}")

        ggml_type, dims, offset = self._tensor_info[name]
        n_elements = 1
        for d in dims:
            n_elements *= int(d)

        # GGUF dims are innermost-first; PyTorch/numpy use outermost-first.
        shape = [int(d) for d in reversed(dims)]

        self._fh.seek(self._data_start + offset)

        if ggml_type == 0:    # F32
            raw = self._fh.read(n_elements * 4)
            arr = np.frombuffer(raw, dtype='<f4').copy()
        elif ggml_type == 1:  # F16
            raw = self._fh.read(n_elements * 2)
            arr = np.frombuffer(raw, dtype='<f2').astype(np.float32)
        elif ggml_type == 30: # BF16  (upper 16 bits of float32, little-endian)
            raw = self._fh.read(n_elements * 2)
            u16 = np.frombuffer(raw, dtype=np.uint16).copy().astype(np.uint32)
            arr = (u16 << 16).view(np.float32)
        elif ggml_type == 8:  # Q8_0
            arr = self._dequant_q8_0(n_elements)
        else:
            raise NotImplementedError(
                f"GGUF quant type {ggml_type} not supported for {name!r}. "
                "Supported: F32(0), F16(1), BF16(30), Q8_0(8)."
            )

        return arr.reshape(shape)

    def _q8_0_2d_shape(self, name: str):
        if name not in self._tensor_info:
            raise KeyError(f"Tensor {name!r} not in GGUF")
        ggml_type, dims, _offset = self._tensor_info[name]
        shape = [int(d) for d in reversed(dims)]
        if ggml_type != 8 or len(shape) != 2:
            raise ValueError(f"Tensor {name!r} is not a 2D Q8_0 tensor")
        rows, cols = shape
        if cols % 32 != 0:
            raise ValueError(f"Q8_0 row width must be divisible by 32, got {cols}")
        return rows, cols

    def get_q8_0_rows(self, name: str, row_start: int, row_end: int) -> np.ndarray:
        """Load and dequantize a contiguous row range from a 2D Q8_0 tensor."""
        rows, cols = self._q8_0_2d_shape(name)
        if not (0 <= row_start < row_end <= rows):
            raise IndexError(f"Invalid row slice [{row_start}, {row_end}) for tensor with {rows} rows")

        ggml_type, dims, tensor_offset = self._tensor_info[name]
        _ = ggml_type, dims
        blocks_per_row = cols // 32
        start_block = row_start * blocks_per_row
        n_blocks = (row_end - row_start) * blocks_per_row

        self._fh.seek(self._data_start + tensor_offset + start_block * 34)
        raw = self._fh.read(n_blocks * 34)
        data = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34).copy()
        scales = data[:, :2].view('<f2').astype(np.float32)
        quants = data[:, 2:].view(np.int8).astype(np.float32)
        return (scales * quants).reshape(row_end - row_start, cols)

    def matvec_q8_0(self, name: str, x: np.ndarray, chunk_rows: int = GGUF_LOGITS_CHUNK_ROWS) -> np.ndarray:
        """Compute y = W @ x for a 2D Q8_0 tensor W without full dequantization."""
        rows, cols = self._q8_0_2d_shape(name)
        xv = np.asarray(x, dtype=np.float32)
        if xv.shape != (cols,):
            raise ValueError(f"matvec shape mismatch for {name!r}: expected ({cols},), got {xv.shape}")

        y = np.empty(rows, dtype=np.float32)
        for start in range(0, rows, chunk_rows):
            end = min(rows, start + chunk_rows)
            w_chunk = self.get_q8_0_rows(name, start, end)
            y[start:end] = w_chunk @ xv
        return y

    def _dequant_q8_0(self, n_elements: int) -> np.ndarray:
        """Q8_0: blocks of 32 × int8 with a leading float16 scale (34 bytes/block)."""
        block_size = 32
        if n_elements % block_size:
            raise ValueError(f"Q8_0: n_elements={n_elements} not divisible by 32")
        n_blocks = n_elements // block_size
        raw  = self._fh.read(n_blocks * 34)
        data = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34).copy()
        # float16 scales: first 2 bytes per block → shape [n_blocks, 1]
        scales = data[:, :2].view('<f2').astype(np.float32)          # [n_blocks, 1]
        # int8 quants: next 32 bytes per block → shape [n_blocks, 32]
        quants = data[:, 2:].view(np.int8).astype(np.float32)        # [n_blocks, 32]
        return (scales * quants).reshape(n_elements)

    def close(self):
        self._fh.close()


# ──────────────────────────────────────────────────────────────────────────────
# GGUF weight accessor (maps HF safetensors key names → GGUF tensor names)
# ──────────────────────────────────────────────────────────────────────────────

class GGUFWeights:
    """
    Drop-in replacement for ShardedWeights that reads from a GGUF file.

    Key mapping follows the llama.cpp QWEN35 architecture definition.
    All tensors are returned as float32 numpy arrays.

    Special reverse transforms applied on load:
    - A_log     : GGUF stores  -exp(A_log) → recovered as  log(-stored)
    - conv1d    : GGUF squeezes [d,1,k] → [d,k]; we restore the 1 dimension
    - ssm_norm  : GGUF adds +1 already; code uses plain w → no transform needed
    """

    def __init__(self, gguf_path: str):
        self.gguf_path = gguf_path
        self.reader = GGUFReader(gguf_path)
        self._cache: dict = {}
        self._concat_cache: dict = {}
        self._cache_max_bytes = GGUF_CACHE_MAX_BYTES
        self._key_map: dict = {}     # HF key  → candidate GGUF name
        self._transforms: dict = {}  # HF key  → optional post-load function
        self._build_mappings()

    def _build_mappings(self):
        arch = str(self.reader.metadata.get('general.architecture', 'qwen35'))
        n_layers = int(self.reader.metadata.get(f'{arch}.block_count', 0))
        if n_layers == 0:
            raise RuntimeError("Could not read block_count from GGUF metadata")

        m = self._key_map
        t = self._transforms

        m['model.language_model.embed_tokens.weight'] = 'token_embd.weight'
        m['model.language_model.norm.weight']          = 'output_norm.weight'

        for n in range(n_layers):
            ph = f'model.language_model.layers.{n}'   # HF prefix
            pg = f'blk.{n}'                            # GGUF prefix

            # --- norms (present in every layer) ---
            m[f'{ph}.input_layernorm.weight']          = f'{pg}.attn_norm.weight'
            m[f'{ph}.post_attention_layernorm.weight'] = f'{pg}.post_attention_norm.weight'

            # --- MLP (present in every layer) ---
            m[f'{ph}.mlp.gate_proj.weight'] = f'{pg}.ffn_gate.weight'
            m[f'{ph}.mlp.down_proj.weight'] = f'{pg}.ffn_down.weight'
            m[f'{ph}.mlp.up_proj.weight']   = f'{pg}.ffn_up.weight'

            # --- full-attention layers ---
            m[f'{ph}.self_attn.q_proj.weight']  = f'{pg}.attn_q.weight'
            m[f'{ph}.self_attn.k_proj.weight']  = f'{pg}.attn_k.weight'
            m[f'{ph}.self_attn.v_proj.weight']  = f'{pg}.attn_v.weight'
            m[f'{ph}.self_attn.o_proj.weight']  = f'{pg}.attn_output.weight'
            m[f'{ph}.self_attn.q_norm.weight']  = f'{pg}.attn_q_norm.weight'
            m[f'{ph}.self_attn.k_norm.weight']  = f'{pg}.attn_k_norm.weight'

            # --- linear-attention (SSM/GDR) layers ---
            m[f'{ph}.linear_attn.in_proj_qkv.weight'] = f'{pg}.attn_qkv.weight'
            m[f'{ph}.linear_attn.in_proj_z.weight']   = f'{pg}.attn_gate.weight'
            m[f'{ph}.linear_attn.in_proj_a.weight']   = f'{pg}.ssm_alpha.weight'
            m[f'{ph}.linear_attn.in_proj_b.weight']   = f'{pg}.ssm_beta.weight'
            m[f'{ph}.linear_attn.out_proj.weight']    = f'{pg}.ssm_out.weight'
            # ssm_norm already has +1 baked in (GGUF conversion adds 1);
            # linear_attn_layer uses it as plain scale → no transform needed.
            m[f'{ph}.linear_attn.norm.weight'] = f'{pg}.ssm_norm.weight'

            # A_log: GGUF stores −exp(A_log); recover original as log(−stored).
            # Note: GGUF name is 'blk.N.ssm_a' (no .weight suffix).
            m[f'{ph}.linear_attn.A_log'] = f'{pg}.ssm_a'
            t[f'{ph}.linear_attn.A_log'] = lambda a: np.log(-a).astype(np.float32)

            # dt_bias: stored as ssm_dt.bias in GGUF (converter renames .dt_bias → .dt_proj.bias)
            m[f'{ph}.linear_attn.dt_bias'] = f'{pg}.ssm_dt.bias'

            # conv1d: GGUF squeezes out the singleton channel dim; restore it.
            m[f'{ph}.linear_attn.conv1d.weight'] = f'{pg}.ssm_conv1d.weight'
            t[f'{ph}.linear_attn.conv1d.weight'] = lambda a: a[:, np.newaxis, :]

        print(f"[GGUF] Key map built for {n_layers} layers ({len(m)} total keys).")

    def _resolve_gguf_key(self, hf_key: str) -> str:
        """Return the actual GGUF tensor name, trying .bias ↔ .weight if needed."""
        primary = self._key_map[hf_key]
        if primary in self.reader._tensor_info:
            return primary
        # Try swapping bias/weight suffix as a fallback
        if primary.endswith('.bias'):
            alt = primary[:-5] + '.weight'
        elif primary.endswith('.weight'):
            alt = primary[:-7] + '.bias'
        else:
            alt = None
        if alt and alt in self.reader._tensor_info:
            return alt
        tried = [primary] + ([alt] if alt else [])
        raise KeyError(
            f"GGUF tensor not found for HF key {hf_key!r}. Tried: {tried}"
        )

    def get(self, hf_key: str) -> np.ndarray:
        if hf_key in self._cache:
            return self._cache[hf_key]
        if hf_key not in self._key_map:
            raise KeyError(f"No GGUF mapping for HF key: {hf_key!r}")
        gguf_key = self._resolve_gguf_key(hf_key)
        arr = self.reader.get_tensor(gguf_key)
        if hf_key in self._transforms:
            arr = self._transforms[hf_key](arr)
        # Keep only small tensors cached to avoid materializing the whole model in RAM.
        if arr.nbytes <= self._cache_max_bytes:
            self._cache[hf_key] = arr
        return arr

    def get_embedding_row(self, token_id: int, key: str = "model.language_model.embed_tokens.weight") -> np.ndarray:
        hf_key = key
        gguf_key = self._resolve_gguf_key(hf_key)
        ggml_type, dims, _offset = self.reader._tensor_info[gguf_key]
        shape = [int(d) for d in reversed(dims)]
        if ggml_type == 8 and len(shape) == 2:
            return self.reader.get_q8_0_rows(gguf_key, int(token_id), int(token_id) + 1)[0]
        return self.get(hf_key)[token_id].astype(np.float32, copy=False)

    def compute_logits(self, x: np.ndarray, key: str = "model.language_model.embed_tokens.weight") -> np.ndarray:
        hf_key = key
        gguf_key = self._resolve_gguf_key(hf_key)
        ggml_type, dims, _offset = self.reader._tensor_info[gguf_key]
        shape = [int(d) for d in reversed(dims)]
        if ggml_type == 8 and len(shape) == 2:
            return self.reader.matvec_q8_0(gguf_key, x, chunk_rows=GGUF_LOGITS_CHUNK_ROWS)
        E = self.get(hf_key)
        return x @ E.T

    def close(self):
        self.reader.close()

    def get_concat(self, keys: list[str], cache_key: str) -> np.ndarray:
        if cache_key not in self._concat_cache:
            self._concat_cache[cache_key] = np.concatenate([self.get(k) for k in keys], axis=0)
        return self._concat_cache[cache_key]


def load_qwen35_config(model_dir, model_id):
    cfg_path = os.path.join(model_dir, "config.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Missing config.json in {model_dir}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    model_type = cfg.get("model_type")
    text_cfg = cfg.get("text_config", cfg)
    if model_type == "qwen3_5":
        rope_params = text_cfg.get("rope_parameters", {})

        layer_types = text_cfg["layer_types"]
        if not all(lt in ("linear_attention", "full_attention") for lt in layer_types):
            raise ValueError("Unexpected layer_types in config; expected linear_attention/full_attention only.")

        return Qwen35Config(
            model_id=model_id,
            model_type=model_type,
            vocab_size=int(text_cfg["vocab_size"]),
            hidden_size=int(text_cfg["hidden_size"]),
            intermediate_size=int(text_cfg["intermediate_size"]),
            num_hidden_layers=int(text_cfg["num_hidden_layers"]),
            layer_types=layer_types,
            num_attention_heads=int(text_cfg["num_attention_heads"]),
            num_key_value_heads=int(text_cfg["num_key_value_heads"]),
            head_dim=int(text_cfg.get("head_dim", text_cfg["hidden_size"] // text_cfg["num_attention_heads"])),
            rope_theta=float(rope_params.get("rope_theta", 10000000.0)),
            partial_rotary_factor=float(rope_params.get("partial_rotary_factor", 0.25)),
            linear_num_key_heads=int(text_cfg["linear_num_key_heads"]),
            linear_num_value_heads=int(text_cfg["linear_num_value_heads"]),
            linear_key_head_dim=int(text_cfg["linear_key_head_dim"]),
            linear_value_head_dim=int(text_cfg["linear_value_head_dim"]),
            linear_conv_kernel_dim=int(text_cfg["linear_conv_kernel_dim"]),
            layers_prefix="model.language_model.layers",
            embed_key="model.language_model.embed_tokens.weight",
            norm_key="model.language_model.norm.weight",
            lm_head_key="model.language_model.embed_tokens.weight",
            attention_variant="qwen3_5",
        )

    if model_type == "qwen3":
        n_layers = int(text_cfg["num_hidden_layers"])
        return Qwen35Config(
            model_id=model_id,
            model_type=model_type,
            vocab_size=int(text_cfg["vocab_size"]),
            hidden_size=int(text_cfg["hidden_size"]),
            intermediate_size=int(text_cfg["intermediate_size"]),
            num_hidden_layers=n_layers,
            layer_types=["full_attention"] * n_layers,
            num_attention_heads=int(text_cfg["num_attention_heads"]),
            num_key_value_heads=int(text_cfg["num_key_value_heads"]),
            head_dim=int(text_cfg.get("head_dim", text_cfg["hidden_size"] // text_cfg["num_attention_heads"])),
            rope_theta=float(text_cfg.get("rope_theta", 1000000.0)),
            partial_rotary_factor=1.0,
            linear_num_key_heads=0,
            linear_num_value_heads=0,
            linear_key_head_dim=0,
            linear_value_head_dim=0,
            linear_conv_kernel_dim=0,
            layers_prefix="model.layers",
            embed_key="model.embed_tokens.weight",
            norm_key="model.norm.weight",
            lm_head_key="lm_head.weight",
            attention_variant="qwen3",
        )

    raise ValueError(f"Unsupported model_type={model_type!r}. This runner supports qwen3 and qwen3_5.")


def load_qwen35_config_from_gguf(reader, model_id: str) -> "Qwen35Config":
    """Build a Qwen35Config directly from GGUF metadata (no config.json needed)."""
    m = reader.metadata
    arch = m.get("general.architecture", "qwen35")
    p = arch + "."  # e.g. "qwen35."

    hidden_size      = int(m[p + "embedding_length"])
    n_layers         = int(m[p + "block_count"])
    n_heads          = int(m[p + "attention.head_count"])
    n_kv_heads       = int(m[p + "attention.head_count_kv"])
    head_dim         = int(m[p + "attention.key_length"])
    intermediate     = int(m[p + "feed_forward_length"])
    rope_theta       = float(m.get(p + "rope.freq_base", 10_000_000.0))
    full_interval    = int(m.get(p + "full_attention_interval", 4))
    ssm_inner        = int(m.get(p + "ssm.inner_size", hidden_size * 2))      # attn_qkv rows / 2
    ssm_state        = int(m.get(p + "ssm.state_size", 128))
    ssm_dt_rank      = int(m.get(p + "ssm.time_step_rank", 32))               # == n_linear_kh * kh_dim / kh_dim
    ssm_conv_kernel  = int(m.get(p + "ssm.conv_kernel", 4))
    ssm_group_count  = int(m.get(p + "ssm.group_count", ssm_dt_rank))

    # rope partial_rotary_factor: sections list encodes split [rot_q, rot_k, pass, ...]
    rope_sections = m.get(p + "rope.dimension_sections", [])
    rope_dim      = int(m.get(p + "rope.dimension_count", head_dim // 4))
    if rope_sections:
        partial_rotary_factor = sum(rope_sections[:2]) / head_dim
    else:
        partial_rotary_factor = rope_dim * 2 / head_dim

    # Derive vocab_size from token_embd.weight shape
    names_info = reader._tensor_info
    if "token_embd.weight" in names_info:
        # dims are innermost-first, so last element is vocab
        vocab_size = int(names_info["token_embd.weight"][1][-1])
    else:
        vocab_size = int(m.get("tokenizer.ggml.n_vocab", 248320))

    # layer_types: full_attention every full_interval-th layer (1-indexed)
    layer_types = []
    for i in range(n_layers):
        if (i + 1) % full_interval == 0:
            layer_types.append("full_attention")
        else:
            layer_types.append("linear_attention")

    # SSM head dimensions
    # ssm.group_count = linear_num_key_heads;  ssm.time_step_rank = linear_num_value_heads
    # (ssm_out weight [hidden, time_step_rank * state_size] confirms time_step_rank → n_vh)
    linear_num_key_heads   = ssm_group_count   # e.g. 16 for 4B
    linear_num_value_heads = ssm_dt_rank       # e.g. 32 for 4B
    linear_key_head_dim    = ssm_state
    linear_value_head_dim  = ssm_state

    return Qwen35Config(
        model_id=model_id,
        model_type="qwen3_5",
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate,
        num_hidden_layers=n_layers,
        layer_types=layer_types,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv_heads,
        head_dim=head_dim,
        rope_theta=rope_theta,
        partial_rotary_factor=partial_rotary_factor,
        linear_num_key_heads=linear_num_key_heads,
        linear_num_value_heads=linear_num_value_heads,
        linear_key_head_dim=linear_key_head_dim,
        linear_value_head_dim=linear_value_head_dim,
        linear_conv_kernel_dim=ssm_conv_kernel,
    )


def resolve_model_dir(model_id, model_path=None, cache_dir=None, download_weights=True):
    if model_path:
        p = os.path.abspath(os.path.expanduser(model_path))
        if not os.path.isdir(p):
            raise FileNotFoundError(f"--model-path does not exist: {p}")
        return p

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is required for --model-id downloads. Install with: pip install huggingface_hub") from exc

    allow_patterns = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
    ]
    if download_weights:
        allow_patterns.extend(["*.safetensors", "*.safetensors.index.json"])

    path = snapshot_download(
        repo_id=model_id,
        cache_dir=cache_dir,
        allow_patterns=allow_patterns,
    )
    return path


def resolve_gguf_path(model_id: str, gguf_file: str, cache_dir=None):
    """
    Download a single GGUF file plus the config/tokenizer for *model_id*.

    Returns (config_dir, gguf_path) where:
    - config_dir  contains config.json, tokenizer files (no weight shards)
    - gguf_path   is the local absolute path to the downloaded .gguf file
    """
    try:
        from huggingface_hub import snapshot_download, hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub required. Install: pip install huggingface_hub"
        ) from exc

    print(f"[GGUF] Downloading config/tokenizer from {model_id!r} ...")
    config_dir = snapshot_download(
        repo_id=model_id,
        cache_dir=cache_dir,
        ignore_patterns=["*.safetensors", "*.safetensors.index.json", "*.gguf", "*.bin"],
    )

    print(f"[GGUF] Downloading {gguf_file!r} from {model_id!r} ...")
    gguf_path = hf_hub_download(
        repo_id=model_id,
        filename=gguf_file,
        cache_dir=cache_dir,
    )
    print(f"[GGUF] Local GGUF path: {gguf_path}")
    return config_dir, os.path.abspath(gguf_path)


def linear_attn_layer(x, w, cfg, layer_idx, conv_state, ssm_state, matmul_backend=None):
    pfx = f"{layer_prefix(cfg, layer_idx)}.linear_attn"

    ln_w = w.get(f"{layer_prefix(cfg, layer_idx)}.input_layernorm.weight")
    xn = rms_norm(x, ln_w, add_one=True)

    W_qkv = w.get(f"{pfx}.in_proj_qkv.weight")
    W_z = w.get(f"{pfx}.in_proj_z.weight")
    W_b = w.get(f"{pfx}.in_proj_b.weight")
    W_a = w.get(f"{pfx}.in_proj_a.weight")
    A_log = w.get(f"{pfx}.A_log")
    dt_bias = w.get(f"{pfx}.dt_bias")
    W_conv = w.get(f"{pfx}.conv1d.weight")
    W_norm = w.get(f"{pfx}.norm.weight")
    W_out = w.get(f"{pfx}.out_proj.weight")

    n_kh = cfg.linear_num_key_heads
    n_vh = cfg.linear_num_value_heads
    kd = cfg.linear_key_head_dim
    vd = cfg.linear_value_head_dim

    key_dim = cfg.linear_key_dim
    val_dim = cfg.linear_value_dim

    mixed_qkv = matvec(xn, W_qkv, matmul_backend)

    conv_state = np.roll(conv_state, -1, axis=1)
    conv_state[:, -1] = mixed_qkv
    mixed_qkv_conv = np.sum(conv_state * W_conv[:, 0, :], axis=1)
    mixed_qkv_act = silu(mixed_qkv_conv)

    q_flat = mixed_qkv_act[:key_dim]
    k_flat = mixed_qkv_act[key_dim:2 * key_dim]
    v_flat = mixed_qkv_act[2 * key_dim:]

    q = q_flat.reshape(n_kh, kd)
    k = k_flat.reshape(n_kh, kd)
    v = v_flat.reshape(n_vh, vd)

    if n_vh % n_kh != 0:
        raise ValueError(f"linear_num_value_heads ({n_vh}) must be divisible by linear_num_key_heads ({n_kh})")

    expand = n_vh // n_kh
    if expand > 1:
        q = np.repeat(q, expand, axis=0)
        k = np.repeat(k, expand, axis=0)

    q = np.stack([l2norm_vec(q[h]) for h in range(n_vh)]) * (1.0 / math.sqrt(kd))
    k = np.stack([l2norm_vec(k[h]) for h in range(n_vh)])

    a_raw = matvec(xn, W_a, matmul_backend)
    g = np.exp(-np.exp(A_log.astype(np.float32)) * softplus(a_raw + dt_bias))

    beta = sigmoid(matvec(xn, W_b, matmul_backend))
    z = matvec(xn, W_z, matmul_backend).reshape(n_vh, vd)

    new_ssm = ssm_state.copy()
    y_out = np.zeros((n_vh, vd), dtype=np.float32)
    for h in range(n_vh):
        new_ssm[h] = new_ssm[h] * g[h]
        kv_mem = new_ssm[h].T @ k[h]
        delta = (v[h] - kv_mem) * beta[h]
        new_ssm[h] = new_ssm[h] + np.outer(k[h], delta)
        y_out[h] = new_ssm[h].T @ q[h]

    # FusedRMSNormGated behavior: plain w scale (not 1+w), then silu gate.
    y_gated = np.zeros((n_vh, vd), dtype=np.float32)
    for h in range(n_vh):
        rms_h = np.sqrt(np.mean(y_out[h] * y_out[h]) + RMS_EPS)
        y_norm = (y_out[h] / rms_h) * W_norm
        y_gated[h] = y_norm * silu(z[h])

    y_flat = y_gated.reshape(-1)
    delta_x = matvec(y_flat, W_out, matmul_backend)

    x2 = x + delta_x
    out = mlp_block(x2, w, cfg, layer_idx, matmul_backend=matmul_backend)
    return out, conv_state, new_ssm


def full_attn_layer_qwen35(x, w, cfg, layer_idx, kv_cache, pos, rope_cos, rope_sin, matmul_backend=None):
    pfx = f"{layer_prefix(cfg, layer_idx)}.self_attn"

    ln_w = w.get(f"{layer_prefix(cfg, layer_idx)}.input_layernorm.weight")
    xn = rms_norm(x, ln_w, add_one=True)

    W_q = w.get(f"{pfx}.q_proj.weight")
    W_k = w.get(f"{pfx}.k_proj.weight")
    W_v = w.get(f"{pfx}.v_proj.weight")
    W_o = w.get(f"{pfx}.o_proj.weight")
    W_qn = w.get(f"{pfx}.q_norm.weight")
    W_kn = w.get(f"{pfx}.k_norm.weight")

    n_q = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    hd = cfg.head_dim

    q_gate = matvec(xn, W_q, matmul_backend).reshape(n_q, hd * 2)
    q = q_gate[:, :hd]
    gate = q_gate[:, hd:]

    k = matvec(xn, W_k, matmul_backend).reshape(n_kv, hd)
    v = matvec(xn, W_v, matmul_backend).reshape(n_kv, hd)

    q = np.stack([rms_norm(q[h], W_qn, add_one=True) for h in range(n_q)])
    k = np.stack([rms_norm(k[h], W_kn, add_one=True) for h in range(n_kv)])

    q = np.stack([apply_rope(q[h:h + 1], pos, rope_cos, rope_sin)[0] for h in range(n_q)])
    k_rope = np.stack([apply_rope(k[h:h + 1], pos, rope_cos, rope_sin)[0] for h in range(n_kv)])

    kv_cache[0][pos] = k_rope
    kv_cache[1][pos] = v

    if n_q % n_kv != 0:
        raise ValueError(f"num_attention_heads ({n_q}) must be divisible by num_key_value_heads ({n_kv})")
    kv_expand = n_q // n_kv

    attn_out = np.zeros((n_q, hd), dtype=np.float32)
    scale = 1.0 / math.sqrt(hd)
    for qh in range(n_q):
        kvh = qh // kv_expand
        K_h = kv_cache[0][:pos + 1, kvh, :]
        V_h = kv_cache[1][:pos + 1, kvh, :]
        scores = K_h @ q[qh] * scale
        probs = softmax(scores)
        attn_out[qh] = probs @ V_h

    attn_flat = attn_out.reshape(-1)
    gate_flat = gate.reshape(-1)
    attn_gated = attn_flat * sigmoid(gate_flat)

    delta = matvec(attn_gated, W_o, matmul_backend)
    x2 = x + delta
    out = mlp_block(x2, w, cfg, layer_idx, matmul_backend=matmul_backend)
    return out, kv_cache


def full_attn_layer_qwen3(x, w, cfg, layer_idx, kv_cache, pos, rope_cos, rope_sin, matmul_backend=None):
    pfx = f"{layer_prefix(cfg, layer_idx)}.self_attn"

    ln_w = w.get(f"{layer_prefix(cfg, layer_idx)}.input_layernorm.weight")
    xn = rms_norm(x, ln_w, add_one=False)

    q_key = f"{pfx}.q_proj.weight"
    k_key = f"{pfx}.k_proj.weight"
    v_key = f"{pfx}.v_proj.weight"
    if hasattr(w, "get_concat"):
        W_qkv = w.get_concat([q_key, k_key, v_key], f"{pfx}.qkv_concat")
    else:
        W_qkv = np.concatenate([w.get(q_key), w.get(k_key), w.get(v_key)], axis=0)
    W_o = w.get(f"{pfx}.o_proj.weight")
    W_qn = w.get(f"{pfx}.q_norm.weight")
    W_kn = w.get(f"{pfx}.k_norm.weight")

    n_q = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    hd = cfg.head_dim

    qkv = matvec(xn, W_qkv, matmul_backend)
    q_end = n_q * hd
    k_end = q_end + n_kv * hd
    q = qkv[:q_end].reshape(n_q, hd)
    k = qkv[q_end:k_end].reshape(n_kv, hd)
    v = qkv[k_end:].reshape(n_kv, hd)

    # Vectorized per-head RMSNorm (avoids n_q/n_kv Python loop iterations)
    eps = RMS_EPS
    q = q * (1.0 / np.sqrt(np.mean(q * q, axis=-1, keepdims=True) + eps)) * W_qn
    k = k * (1.0 / np.sqrt(np.mean(k * k, axis=-1, keepdims=True) + eps)) * W_kn

    # Vectorized RoPE for all heads at once
    pos_idx = np.array([pos])
    q = apply_rope_batch(q[np.newaxis], pos_idx, rope_cos, rope_sin)[0]   # [n_q, hd]
    k_rope = apply_rope_batch(k[np.newaxis], pos_idx, rope_cos, rope_sin)[0]  # [n_kv, hd]

    kv_cache[0][pos] = k_rope
    kv_cache[1][pos] = v

    if n_q % n_kv != 0:
        raise ValueError(f"num_attention_heads ({n_q}) must be divisible by num_key_value_heads ({n_kv})")
    kv_expand = n_q // n_kv

    # Vectorized GQA attention: expand KV heads to match Q heads
    scale = 1.0 / math.sqrt(hd)
    seq_len = pos + 1
    K_all = kv_cache[0][:seq_len]  # [seq, n_kv, hd]
    V_all = kv_cache[1][:seq_len]  # [seq, n_kv, hd]
    # Expand KV: [seq, n_kv, hd] -> [seq, n_q, hd]
    K_exp = np.repeat(K_all, kv_expand, axis=1)   # [seq, n_q, hd]
    V_exp = np.repeat(V_all, kv_expand, axis=1)   # [seq, n_q, hd]
    # scores: [n_q, seq] = q[n_q,hd] @ K_exp[seq,n_q,hd].T -> einsum
    scores = np.einsum('qh,sqh->qs', q, K_exp) * scale  # [n_q, seq]
    # softmax per head
    scores64 = scores.astype(np.float64)
    scores64 -= scores64.max(axis=-1, keepdims=True)
    probs = np.exp(scores64)
    probs /= probs.sum(axis=-1, keepdims=True)
    probs = probs.astype(np.float32)
    # attn output: [n_q, hd] = probs[n_q,seq] @ V_exp[seq,n_q,hd]
    attn_out = np.einsum('qs,sqh->qh', probs, V_exp)  # [n_q, hd]

    attn_flat = attn_out.reshape(-1)
    delta = matvec(attn_flat, W_o, matmul_backend)
    x2 = x + delta
    out = mlp_block(x2, w, cfg, layer_idx, matmul_backend=matmul_backend)
    return out, kv_cache


def mlp_block(x, w, cfg, layer_idx, matmul_backend=None):
    pfx = layer_prefix(cfg, layer_idx)

    ln2_w = w.get(f"{pfx}.post_attention_layernorm.weight")
    gate_key = f"{pfx}.mlp.gate_proj.weight"
    up_key = f"{pfx}.mlp.up_proj.weight"
    if hasattr(w, "get_concat"):
        W_gate_up = w.get_concat([gate_key, up_key], f"{pfx}.mlp.gate_up_concat")
    else:
        W_gate_up = np.concatenate([w.get(gate_key), w.get(up_key)], axis=0)
    W_down = w.get(f"{pfx}.mlp.down_proj.weight")

    add_one = (cfg.attention_variant == "qwen3_5")
    xn = rms_norm(x, ln2_w, add_one=add_one)
    gate_up = matvec(xn, W_gate_up, matmul_backend)
    mid = gate_up.shape[0] // 2
    gate = silu(gate_up[:mid])
    up = gate_up[mid:]
    down = matvec(gate * up, W_down, matmul_backend)

    return x + down


class Qwen35Model:
    def __init__(self, cfg, max_seq, model_dir=None, gguf_path=None, matmul_backend=None):
        self.cfg = cfg
        self.matmul_backend = matmul_backend
        if gguf_path:
            self.w = GGUFWeights(gguf_path)
            print(f"[Weights] Using GGUF: {os.path.basename(gguf_path)}")
        elif model_dir:
            self.w = ShardedWeights(model_dir)
        else:
            raise ValueError("Qwen35Model requires either model_dir or gguf_path")

        self.rope_cos, self.rope_sin = build_rope_cache(
            max_seq=max_seq,
            head_dim=cfg.head_dim,
            theta=cfg.rope_theta,
            partial_factor=cfg.partial_rotary_factor,
        )

        self.full_attn_layers = [i for i, lt in enumerate(cfg.layer_types) if lt == "full_attention"]
        self.linear_layers = [i for i, lt in enumerate(cfg.layer_types) if lt == "linear_attention"]

        self.kv_caches = {
            li: (
                np.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=np.float32),
                np.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=np.float32),
            )
            for li in self.full_attn_layers
        }

        self.conv_states = {
            li: np.zeros((cfg.linear_qkv_dim, cfg.linear_conv_kernel_dim), dtype=np.float32)
            for li in self.linear_layers
        }
        self.ssm_states = {
            li: np.zeros(
                (cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
                dtype=np.float32,
            )
            for li in self.linear_layers
        }

        self.pos = 0

        self._preload_weights()
        self._qwen3_layer_weights = self._build_qwen3_layer_weights()

    def _build_qwen3_layer_weights(self):
        if self.cfg.attention_variant != "qwen3" or not all(
            lt == "full_attention" for lt in self.cfg.layer_types
        ):
            return None

        bundles = []
        for li in range(self.cfg.num_hidden_layers):
            pfx = layer_prefix(self.cfg, li)
            attn_pfx = f"{pfx}.self_attn"
            bundles.append(
                Qwen3LayerWeights(
                    ln1_w=self.w.get(f"{pfx}.input_layernorm.weight"),
                    qkv_w=self.w.get_concat(
                        [
                            f"{attn_pfx}.q_proj.weight",
                            f"{attn_pfx}.k_proj.weight",
                            f"{attn_pfx}.v_proj.weight",
                        ],
                        f"{attn_pfx}.qkv_concat",
                    ),
                    o_w=self.w.get(f"{attn_pfx}.o_proj.weight"),
                    q_norm_w=self.w.get(f"{attn_pfx}.q_norm.weight"),
                    k_norm_w=self.w.get(f"{attn_pfx}.k_norm.weight"),
                    ln2_w=self.w.get(f"{pfx}.post_attention_layernorm.weight"),
                    gate_up_w=self.w.get_concat(
                        [
                            f"{pfx}.mlp.gate_proj.weight",
                            f"{pfx}.mlp.up_proj.weight",
                        ],
                        f"{pfx}.mlp.gate_up_concat",
                    ),
                    down_w=self.w.get(f"{pfx}.mlp.down_proj.weight"),
                    n_q=self.cfg.num_attention_heads,
                    n_kv=self.cfg.num_key_value_heads,
                    hd=self.cfg.head_dim,
                    kv_expand=self.cfg.num_attention_heads // self.cfg.num_key_value_heads,
                )
            )
        return bundles

    def _preload_weights(self):
        """Pre-load all layer weights into tensor cache to avoid first-token delay."""
        if isinstance(self.w, GGUFWeights):
            return  # GGUF has its own lazy loading; skip
        cfg = self.cfg
        print("[Weights] Preloading all layer weights...", end=" ", flush=True)
        keys = [cfg.embed_key, cfg.norm_key, cfg.lm_head_key]
        for li in range(cfg.num_hidden_layers):
            pfx = layer_prefix(cfg, li)
            lt = cfg.layer_types[li]
            if lt == "full_attention":
                apfx = f"{pfx}.self_attn"
                keys += [
                    f"{pfx}.input_layernorm.weight",
                    f"{apfx}.q_proj.weight", f"{apfx}.k_proj.weight",
                    f"{apfx}.v_proj.weight", f"{apfx}.o_proj.weight",
                    f"{apfx}.q_norm.weight", f"{apfx}.k_norm.weight",
                ]
            else:
                lpfx = f"{pfx}.linear_attn"
                keys += [
                    f"{pfx}.input_layernorm.weight",
                    f"{lpfx}.in_proj_qkv.weight", f"{lpfx}.in_proj_z.weight",
                    f"{lpfx}.in_proj_a.weight", f"{lpfx}.in_proj_beta.weight",
                    f"{lpfx}.out_proj.weight",
                    f"{lpfx}.conv1d.weight", f"{lpfx}.conv1d.bias",
                ]
            keys += [
                f"{pfx}.post_attention_layernorm.weight",
                f"{pfx}.mlp.gate_proj.weight",
                f"{pfx}.mlp.up_proj.weight",
                f"{pfx}.mlp.down_proj.weight",
            ]
        for key in keys:
            try:
                self.w.get(key)
            except (KeyError, Exception):
                pass
        print("done")

    def _batch_mlp(self, X, li):
        """Batch MLP block: X [seq, hidden] -> [seq, hidden]."""
        pfx = layer_prefix(self.cfg, li)
        ln2_w = self.w.get(f"{pfx}.post_attention_layernorm.weight")
        gate_key = f"{pfx}.mlp.gate_proj.weight"
        up_key = f"{pfx}.mlp.up_proj.weight"
        if hasattr(self.w, "get_concat"):
            W_gate_up = self.w.get_concat([gate_key, up_key], f"{pfx}.mlp.gate_up_concat")
        else:
            W_gate_up = np.concatenate([self.w.get(gate_key), self.w.get(up_key)], axis=0)
        W_down = self.w.get(f"{pfx}.mlp.down_proj.weight")
        Xn = batch_rms_norm(X, ln2_w, add_one=False)
        gate_up = matmul(Xn, W_gate_up, self.matmul_backend)
        mid = gate_up.shape[1] // 2
        gate = silu(gate_up[:, :mid])
        up = gate_up[:, mid:]
        down = matmul(gate * up, W_down, self.matmul_backend)
        return X + down

    def _qwen3_layer_forward(self, x, li, pos):
        bundle = self._qwen3_layer_weights[li]
        kv_cache = self.kv_caches[li]

        xn = rms_norm(x, bundle.ln1_w, add_one=False)
        qkv = matvec(xn, bundle.qkv_w, self.matmul_backend)
        q_end = bundle.n_q * bundle.hd
        k_end = q_end + bundle.n_kv * bundle.hd
        q = qkv[:q_end].reshape(bundle.n_q, bundle.hd)
        k = qkv[q_end:k_end].reshape(bundle.n_kv, bundle.hd)
        v = qkv[k_end:].reshape(bundle.n_kv, bundle.hd)

        eps = RMS_EPS
        q = q * (1.0 / np.sqrt(np.mean(q * q, axis=-1, keepdims=True) + eps)) * bundle.q_norm_w
        k = k * (1.0 / np.sqrt(np.mean(k * k, axis=-1, keepdims=True) + eps)) * bundle.k_norm_w

        pos_idx = np.array([pos])
        q = apply_rope_batch(q[np.newaxis], pos_idx, self.rope_cos, self.rope_sin)[0]
        k_rope = apply_rope_batch(k[np.newaxis], pos_idx, self.rope_cos, self.rope_sin)[0]

        kv_cache[0][pos] = k_rope
        kv_cache[1][pos] = v

        seq_len = pos + 1
        K_sel = kv_cache[0][:seq_len][:, np.arange(bundle.n_q) // bundle.kv_expand, :]
        V_sel = kv_cache[1][:seq_len][:, np.arange(bundle.n_q) // bundle.kv_expand, :]
        scores = np.einsum('qh,sqh->qs', q, K_sel) * (1.0 / math.sqrt(bundle.hd))
        scores -= scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(axis=-1, keepdims=True)
        attn_out = np.einsum('qs,sqh->qh', probs, V_sel)

        x2 = x + matvec(attn_out.reshape(-1), bundle.o_w, self.matmul_backend)

        xn2 = rms_norm(x2, bundle.ln2_w, add_one=False)
        gate_up = matvec(xn2, bundle.gate_up_w, self.matmul_backend)
        mid = gate_up.shape[0] // 2
        gate = silu(gate_up[:mid])
        up = gate_up[mid:]
        down = matvec(gate * up, bundle.down_w, self.matmul_backend)
        return x2 + down

    def _qwen3_layer_prefill(self, X, li, start_pos):
        bundle = self._qwen3_layer_weights[li]
        kv_cache = self.kv_caches[li]

        Xn = batch_rms_norm(X, bundle.ln1_w, add_one=False)
        QKV = matmul(Xn, bundle.qkv_w, self.matmul_backend)

        seq = X.shape[0]
        q_end = bundle.n_q * bundle.hd
        k_end = q_end + bundle.n_kv * bundle.hd
        Q = QKV[:, :q_end].reshape(seq, bundle.n_q, bundle.hd)
        K = QKV[:, q_end:k_end].reshape(seq, bundle.n_kv, bundle.hd)
        V = QKV[:, k_end:].reshape(seq, bundle.n_kv, bundle.hd)

        def _head_rms(H, w, eps=RMS_EPS):
            rms = np.sqrt(np.mean(H * H, axis=-1, keepdims=True) + eps)
            return (H / rms) * w

        Q = _head_rms(Q, bundle.q_norm_w)
        K = _head_rms(K, bundle.k_norm_w)

        positions = np.arange(start_pos, start_pos + seq)
        Q = apply_rope_batch(Q, positions, self.rope_cos, self.rope_sin)
        K = apply_rope_batch(K, positions, self.rope_cos, self.rope_sin)

        kv_cache[0][start_pos:start_pos + seq] = K
        kv_cache[1][start_pos:start_pos + seq] = V

        K_sel = K[:, np.arange(bundle.n_q) // bundle.kv_expand, :]
        V_sel = V[:, np.arange(bundle.n_q) // bundle.kv_expand, :]
        scores = np.einsum('shd,thd->hst', Q, K_sel) * (1.0 / math.sqrt(bundle.hd))
        causal = np.triu(np.ones((seq, seq), dtype=bool), k=1)
        scores[:, causal] = -1e30
        scores64 = scores.astype(np.float64)
        scores64 -= scores64.max(axis=-1, keepdims=True)
        probs = np.exp(scores64)
        probs /= probs.sum(axis=-1, keepdims=True)
        probs = probs.astype(np.float32)
        attn_out = np.einsum('hst,thd->shd', probs, V_sel)

        X2 = X + matmul(attn_out.reshape(seq, -1), bundle.o_w, self.matmul_backend)
        Xn2 = batch_rms_norm(X2, bundle.ln2_w, add_one=False)
        gate_up = matmul(Xn2, bundle.gate_up_w, self.matmul_backend)
        mid = gate_up.shape[1] // 2
        gate = silu(gate_up[:, :mid])
        up = gate_up[:, mid:]
        down = matmul(gate * up, bundle.down_w, self.matmul_backend)
        return X2 + down

    def _batch_full_attn_qwen3(self, X, li, start_pos):
        """Batched qwen3 full-attention layer.  X: [seq, hidden].
        Populates KV caches for positions start_pos..start_pos+seq-1.
        Returns updated X of same shape.
        """
        pfx = f"{layer_prefix(self.cfg, li)}.self_attn"
        ln_w = self.w.get(f"{layer_prefix(self.cfg, li)}.input_layernorm.weight")
        Xn = batch_rms_norm(X, ln_w, add_one=False)

        q_key = f"{pfx}.q_proj.weight"
        k_key = f"{pfx}.k_proj.weight"
        v_key = f"{pfx}.v_proj.weight"
        if hasattr(self.w, "get_concat"):
            W_qkv = self.w.get_concat([q_key, k_key, v_key], f"{pfx}.qkv_concat")
        else:
            W_qkv = np.concatenate([self.w.get(q_key), self.w.get(k_key), self.w.get(v_key)], axis=0)
        W_o = self.w.get(f"{pfx}.o_proj.weight")
        W_qn = self.w.get(f"{pfx}.q_norm.weight")
        W_kn = self.w.get(f"{pfx}.k_norm.weight")

        seq = X.shape[0]
        n_q  = self.cfg.num_attention_heads
        n_kv = self.cfg.num_key_value_heads
        hd   = self.cfg.head_dim

        # Batch fused QKV projection
        QKV = matmul(Xn, W_qkv, self.matmul_backend)
        q_end = n_q * hd
        k_end = q_end + n_kv * hd
        Q = QKV[:, :q_end].reshape(seq, n_q, hd)
        K = QKV[:, q_end:k_end].reshape(seq, n_kv, hd)
        V = QKV[:, k_end:].reshape(seq, n_kv, hd)

        # Per-head RMS norm — fully vectorized: [seq, n_heads, hd]
        def _batch_head_rms_norm(H, w, eps=RMS_EPS):
            # H: [seq, n_heads, hd], w: [hd]
            rms = np.sqrt(np.mean(H * H, axis=-1, keepdims=True) + eps)
            return (H / rms) * w

        Q = _batch_head_rms_norm(Q, W_qn)
        K = _batch_head_rms_norm(K, W_kn)

        # Apply RoPE (vectorized)
        positions = np.arange(start_pos, start_pos + seq)
        Q = apply_rope_batch(Q, positions, self.rope_cos, self.rope_sin)
        K = apply_rope_batch(K, positions, self.rope_cos, self.rope_sin)

        # Store to KV cache (vectorized slice assign)
        kv_cache = self.kv_caches[li]
        kv_cache[0][start_pos : start_pos + seq] = K
        kv_cache[1][start_pos : start_pos + seq] = V

        # Causal self-attention (vectorized per query position)
        kv_expand = n_q // n_kv
        scale = 1.0 / math.sqrt(hd)
        attn_out = np.zeros((seq, n_q, hd), dtype=np.float32)
        # Expand K and V to match n_q heads
        if kv_expand > 1:
            K_full = np.repeat(K, kv_expand, axis=1)   # [seq, n_q, hd]
            V_full = np.repeat(V, kv_expand, axis=1)
        else:
            K_full = K
            V_full = V

        for s in range(seq):
            end = start_pos + s + 1
            # K_ctx: [end, n_q, hd], Q[s]: [n_q, hd]
            K_ctx = kv_cache[0][:end]  # [end, n_kv, hd]
            V_ctx = kv_cache[1][:end]  # [end, n_kv, hd]
            if kv_expand > 1:
                K_ctx = np.repeat(K_ctx, kv_expand, axis=1)  # [end, n_q, hd]
                V_ctx = np.repeat(V_ctx, kv_expand, axis=1)
            # scores: [n_q, end]
            scores = np.einsum('h d, t h d -> h t', Q[s], K_ctx) * scale
            scores64 = scores.astype(np.float64)
            scores64 -= scores64.max(axis=-1, keepdims=True)
            probs = np.exp(scores64)
            probs /= probs.sum(axis=-1, keepdims=True)
            probs = probs.astype(np.float32)
            # attn_out[s]: [n_q, hd]
            attn_out[s] = np.einsum('h t, t h d -> h d', probs, V_ctx)

        attn_flat = attn_out.reshape(seq, -1)
        delta = matmul(attn_flat, W_o, self.matmul_backend)
        X2 = X + delta
        return self._batch_mlp(X2, li)

    def prefill_batch(self, token_ids: list[int]) -> np.ndarray:
        """Process all prompt tokens as one batch using M=seq_len GEMMs.

        Returns the hidden state of the LAST token (ready for logit projection).
        After calling, self.pos is advanced by len(token_ids).
        """
        seq_len = len(token_ids)
        E = self.w.get(self.cfg.embed_key)
        X = E[token_ids].astype(np.float32)  # [seq_len, hidden]

        start_pos = self.pos
        for li in range(self.cfg.num_hidden_layers):
            lt = self.cfg.layer_types[li]
            if lt == "full_attention" and self.cfg.attention_variant == "qwen3":
                X = self._qwen3_layer_prefill(X, li, start_pos)
            else:
                # Fallback: process token-by-token for unsupported layer types
                for s in range(seq_len):
                    x = X[s]
                    if lt == "full_attention":
                        x, self.kv_caches[li] = full_attn_layer_qwen35(
                            x, self.w, self.cfg, li, self.kv_caches[li],
                            start_pos + s, self.rope_cos, self.rope_sin,
                            matmul_backend=self.matmul_backend,
                        )
                    else:
                        x, self.conv_states[li], self.ssm_states[li] = linear_attn_layer(
                            x, self.w, self.cfg, li, self.conv_states[li], self.ssm_states[li],
                            matmul_backend=self.matmul_backend,
                        )
                    X[s] = x
            if (li + 1) % max(1, self.cfg.num_hidden_layers // 4) == 0:
                print(f"  [Prefill] Layer {li} done", flush=True)

        W_norm = self.w.get(self.cfg.norm_key)
        add_one = (self.cfg.attention_variant == "qwen3_5")
        X_norm = batch_rms_norm(X, W_norm, add_one=add_one)
        self.pos += seq_len
        return X_norm[-1]  # hidden state of last prompt token

    def forward_token(self, token_id, verbose=False):
        x = self.w.get_embedding_row(token_id, self.cfg.embed_key).astype(np.float32, copy=False)

        pos = self.pos
        for li in range(self.cfg.num_hidden_layers):
            lt = self.cfg.layer_types[li]
            if lt == "full_attention":
                if self.cfg.attention_variant == "qwen3" and self._qwen3_layer_weights is not None:
                    x = self._qwen3_layer_forward(x, li, pos)
                elif self.cfg.attention_variant == "qwen3":
                    x, self.kv_caches[li] = full_attn_layer_qwen3(
                        x, self.w, self.cfg, li, self.kv_caches[li], pos, self.rope_cos, self.rope_sin,
                        matmul_backend=self.matmul_backend,
                    )
                else:
                    x, self.kv_caches[li] = full_attn_layer_qwen35(
                        x, self.w, self.cfg, li, self.kv_caches[li], pos, self.rope_cos, self.rope_sin,
                        matmul_backend=self.matmul_backend,
                    )
            else:
                x, self.conv_states[li], self.ssm_states[li] = linear_attn_layer(
                    x, self.w, self.cfg, li, self.conv_states[li], self.ssm_states[li],
                    matmul_backend=self.matmul_backend,
                )

            if (li + 1) % max(1, self.cfg.num_hidden_layers // 4) == 0:
                if verbose:
                    print(f"  Layer {li} done", flush=True)

        W_norm = self.w.get(self.cfg.norm_key)
        add_one = (self.cfg.attention_variant == "qwen3_5")
        x = rms_norm(x, W_norm, add_one=add_one)
        if self.matmul_backend is not None and not backend_matvec_is_cpu(self.matmul_backend):
            lm_head = self.w.get(self.cfg.lm_head_key)
            logits = matvec_chunked(x, lm_head, MAX_NPU_LOGITS_CHUNK, self.matmul_backend)
        else:
            logits = self.w.compute_logits(x, self.cfg.lm_head_key)

        self.pos += 1
        return logits


def sample_token(logits, temperature=1.0, top_k=50, top_p=0.9):
    if temperature == 0.0:
        return int(np.argmax(logits))

    logits = logits.astype(np.float64)
    logits /= temperature

    if top_k > 0:
        idx = np.argpartition(logits, -top_k)[-top_k:]
        mask = np.full(len(logits), -1e10, dtype=np.float64)
        mask[idx] = logits[idx]
        logits = mask

    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()

    if top_p < 1.0:
        sorted_idx = np.argsort(-probs)
        cumsum = np.cumsum(probs[sorted_idx])
        cutoff = np.searchsorted(cumsum, top_p)
        removed = sorted_idx[cutoff + 1:]
        probs[removed] = 0.0
        probs /= probs.sum()

    return int(np.random.choice(len(probs), p=probs))


def print_model_summary(cfg):
    print("[Model Config]")
    print(f"  model_id                 : {cfg.model_id}")
    print(f"  hidden_size              : {cfg.hidden_size}")
    print(f"  num_hidden_layers        : {cfg.num_hidden_layers}")
    print(f"  vocab_size               : {cfg.vocab_size}")
    print(f"  full attention heads     : {cfg.num_attention_heads}")
    print(f"  full kv heads            : {cfg.num_key_value_heads}")
    print(f"  linear key/value heads   : {cfg.linear_num_key_heads}/{cfg.linear_num_value_heads}")
    print(f"  linear key/value headdim : {cfg.linear_key_head_dim}/{cfg.linear_value_head_dim}")


def main():
    parser = argparse.ArgumentParser(description="Qwen3.5 inference (config-driven)")
    parser.add_argument("--prompt", default="Machine learning is", help="Input prompt")
    parser.add_argument("--max-tokens", type=int, default=20, help="Tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (0=greedy)")
    parser.add_argument("--top-k", type=int, default=40, help="Top-K sampling")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-P nucleus sampling")

    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Hugging Face model id (Qwen3.5 family)")
    parser.add_argument("--model-path", default=None, help="Local model directory (skip download)")
    parser.add_argument("--cache-dir", default=None, help="Optional Hugging Face cache dir")
    parser.add_argument(
        "--gguf-file", default=None, metavar="FILENAME",
        help="GGUF filename to load (e.g. Qwen3.5-4B-Q8_0.gguf). "
             "Downloaded from --model-id unless --model-path gives a local dir.",
    )
    parser.add_argument("--npu-matmul-exe", default=None, help="Path to whole_array.exe for NPU-backed GEMMs")
    parser.add_argument("--npu-xclbin", default=None, help="Path to whole_array xclbin")
    parser.add_argument("--npu-instr", default=None, help="Path to whole_array instruction file")
    parser.add_argument("--npu-manifest", default=None, help="Path to a shape-dispatch manifest for whole_array NPU GEMMs")
    parser.add_argument("--npu-build-artifacts", action="store_true", help="Auto-build the required whole_array xclbins for this Qwen safetensors model")
    parser.add_argument("--npu-artifact-dir", default=None, help="Directory for generated NPU manifest and artifacts metadata")
    parser.add_argument("--npu-padded-m", type=int, default=128, help="Row padding used by the NPU GEMM backend")
    parser.add_argument("--npu-output-dtype", default="f32", choices=["bf16", "f32"], help="Output dtype expected from the NPU GEMM build")
    parser.add_argument("--npu-min-batch", type=int, default=32,
                        help="Minimum batch (M) size hint for the NPU dispatcher. "
                             "Default 32. Set to 1 to force all GEMMs through NPU.")
    parser.add_argument("--download-only", action="store_true", help="Download/cache model files and exit")
    parser.add_argument(
        "--force-load",
        action="store_true",
        help="Bypass the RAM safety check and attempt to run anyway",
    )
    parser.add_argument("--seed", type=int, default=0, help="RNG seed")

    parser.add_argument("--list-popular", action="store_true", help="List commonly used Qwen3.5 model ids")
    parser.add_argument("--show-roadmap", action="store_true", help="Show multi-architecture roadmap and exit")
    args = parser.parse_args()

    if args.list_popular:
        print("Popular Qwen3.5 models:")
        for mid in POPULAR_QWEN35_MODELS:
            print(f"  - {mid}")
        return

    if args.show_roadmap:
        print(ROADMAP_TEXT)
        return

    np.random.seed(args.seed)

    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("ERROR: pip install transformers")
        sys.exit(1)

    print("=== Qwen3.5 Config-Driven Inference ===")
    print(f"Model ID    : {args.model_id}")
    print(f"Prompt      : {args.prompt!r}")
    print(f"Max tokens  : {args.max_tokens}")
    print(f"Temperature : {args.temperature}")
    print()

    # ── resolve paths (safetensors or GGUF) ───────────────────────────────────
    gguf_path = None
    if args.gguf_file:
        if args.model_path:
            # Local: config dir and GGUF file are both under --model-path
            config_dir = os.path.abspath(os.path.expanduser(args.model_path))
            raw = args.gguf_file
            gguf_path = raw if os.path.isabs(raw) else os.path.join(config_dir, raw)
        else:
            config_dir, gguf_path = resolve_gguf_path(
                args.model_id, args.gguf_file, args.cache_dir
            )
        if not os.path.isfile(gguf_path):
            print(f"ERROR: GGUF file not found: {gguf_path}")
            sys.exit(1)
        model_dir = None
        print(f"[Resolve] Config/tokenizer dir : {config_dir}")
        print(f"[Resolve] GGUF file            : {gguf_path}")
    else:
        print("[Resolve] Locating/downloading model snapshot...")
        config_dir = resolve_model_dir(
            model_id=args.model_id,
            model_path=args.model_path,
            cache_dir=args.cache_dir,
            download_weights=True,
        )
        model_dir = config_dir
        print(f"[Resolve] Model directory: {config_dir}")

    if gguf_path:
        cfg_json = os.path.join(config_dir, "config.json")
        if os.path.exists(cfg_json):
            cfg = load_qwen35_config(config_dir, args.model_id)
        else:
            print("[Config] No config.json — deriving config from GGUF metadata...")
            _gguf_reader_tmp = GGUFReader(gguf_path)
            cfg = load_qwen35_config_from_gguf(_gguf_reader_tmp, args.model_id)
            _gguf_reader_tmp.close()
    else:
        cfg = load_qwen35_config(config_dir, args.model_id)
    print_model_summary(cfg)

    if args.download_only:
        print("\n[Download-only] Model snapshot is available locally.")
        return

    # ── memory check ──────────────────────────────────────────────────────────
    if gguf_path:
        check_gguf_memory(gguf_path, force_load=args.force_load)
    else:
        check_model_memory(
            _estimate_safetensors_memory(config_dir),
            "safetensors model",
            force_load=args.force_load,
        )

    print("\n[Tokenizer] Loading...")
    _tok_source = config_dir
    if gguf_path and not os.path.exists(os.path.join(config_dir, "config.json")):
        # GGUF repo has no tokenizer files; use the base model repo listed in GGUF metadata
        _gguf_reader_tok = GGUFReader(gguf_path)
        base_url = _gguf_reader_tok.metadata.get("general.base_model.0.repo_url", "")
        _gguf_reader_tok.close()
        # Extract "Org/Name" from https://huggingface.co/Org/Name
        if base_url.startswith("https://huggingface.co/"):
            _tok_source = base_url[len("https://huggingface.co/"):]
            print(f"[Tokenizer] Falling back to base model: {_tok_source!r}")
        else:
            print(f"[Tokenizer] WARNING: could not determine base model from GGUF metadata; trying {config_dir!r}")
    tok = AutoTokenizer.from_pretrained(_tok_source, trust_remote_code=True)
    eos_id = tok.eos_token_id
    print(f"[Tokenizer] EOS={eos_id}  Vocab={tok.vocab_size}")

    prompt_ids = tok.encode(args.prompt)
    if not prompt_ids:
        print("ERROR: Prompt produced no tokens.")
        sys.exit(1)

    max_seq = len(prompt_ids) + args.max_tokens + 8
    print(f"[Runtime] Allocating state for max_seq={max_seq}")

    matmul_backend = None
    npu_args = [args.npu_matmul_exe, args.npu_xclbin, args.npu_instr]
    if args.npu_build_artifacts or args.npu_manifest or any(npu_args):
        if gguf_path:
            print("ERROR: NPU matmul backend currently supports safetensors models only.")
            sys.exit(1)

    if args.npu_build_artifacts:
        artifact_dir = args.npu_artifact_dir
        if artifact_dir is None:
            artifact_dir = os.path.join(config_dir, ".npu_artifacts")
        artifact_dir = os.path.abspath(os.path.expanduser(artifact_dir))
        manifest_path = os.path.join(artifact_dir, "whole_array_manifest.json")
        whole_array_dir = os.path.dirname(os.path.abspath(__file__))
        print(f"[NPU] Building required whole_array xclbins into manifest: {manifest_path}")
        manifest_built = QwenNpuArtifactBuilder(
            QwenNpuBuildConfig(
                whole_array_dir=Path(whole_array_dir),
                model_dir=Path(config_dir),
                manifest_path=Path(manifest_path),
                padded_m=args.npu_padded_m,
                dtype_out=args.npu_output_dtype,
            )
        ).build()
        args.npu_manifest = str(manifest_built)

    if args.npu_manifest:
        matmul_backend = make_npu_dispatcher(args.npu_manifest, min_npu_m=args.npu_min_batch)
        print(f"[NPU] Enabled whole_array dispatcher from manifest: {args.npu_manifest}")
    elif any(npu_args):
        if not all(npu_args):
            print("ERROR: --npu-matmul-exe, --npu-xclbin, and --npu-instr must be provided together.")
            sys.exit(1)
        matmul_backend = WholeArrayNpuMatmul(
            WholeArrayNpuConfig(
                exe_path=os.path.abspath(os.path.expanduser(args.npu_matmul_exe)),
                xclbin_path=os.path.abspath(os.path.expanduser(args.npu_xclbin)),
                instr_path=os.path.abspath(os.path.expanduser(args.npu_instr)),
                padded_m=args.npu_padded_m,
                output_dtype=args.npu_output_dtype,
            )
        )
        print(f"[NPU] Enabled whole_array matmul backend with padded_m={args.npu_padded_m}")

    model = Qwen35Model(
        cfg=cfg,
        max_seq=max_seq,
        model_dir=model_dir,
        gguf_path=gguf_path,
        matmul_backend=matmul_backend,
    )

    if (
        model.matmul_backend is not None
        and backend_matvec_is_cpu(model.matmul_backend)
        and cfg.attention_variant == "qwen3"
        and all(lt == "full_attention" for lt in cfg.layer_types)
    ):
        print("[NPU] Hybrid mode: decode/prefill prefer CPU fast path for M=1 workloads.")
        model.matmul_backend = None

    print(f"[Encode] Prompt tokens ({len(prompt_ids)}): {prompt_ids}")

    # Determine if batched prefill is possible
    use_batch_prefill = (
        len(prompt_ids) > 1
        and cfg.attention_variant == "qwen3"
        and all(lt == "full_attention" for lt in cfg.layer_types)
    )

    print("\n[Prefill] Processing prompt...")
    t_prefill = time.time()
    if use_batch_prefill and len(prompt_ids) > 1:
        print(f"[Prefill] Batched mode: processing {len(prompt_ids)} tokens simultaneously")
        last_hidden = model.prefill_batch(prompt_ids)
        # Compute logits for the last prompt token
        if model.matmul_backend is not None and not backend_matvec_is_cpu(model.matmul_backend):
            lm_head = model.w.get(model.cfg.lm_head_key)
            first_logits = matvec_chunked(last_hidden, lm_head, MAX_NPU_LOGITS_CHUNK, model.matmul_backend)
        else:
            first_logits = model.w.compute_logits(last_hidden, model.cfg.lm_head_key)
        t_prefill_done = time.time()
        prefill_s = t_prefill_done - t_prefill
        print(f"[Prefill] Done in {prefill_s:.2f}s ({len(prompt_ids)/prefill_s:.1f} tok/s)")
        next_token = sample_token(first_logits, args.temperature, args.top_k, args.top_p)
        generated = [next_token]
        print(f"\n[Generate] First token: {tok.decode([next_token])!r}")
    else:
        for tid in prompt_ids[:-1]:
            _ = model.forward_token(tid, verbose=True)
        t_prefill_done = time.time()
        generated = []
        next_token = prompt_ids[-1]

    print("\n[Generate] Starting autoregressive decoding...")
    t_decode = time.time()

    for step in range(args.max_tokens - len(generated)):
        t_step = time.time()
        logits = model.forward_token(next_token, verbose=False)
        dt_ms = (time.time() - t_step) * 1000

        next_token = sample_token(logits, args.temperature, args.top_k, args.top_p)
        generated.append(next_token)

        decoded = tok.decode([next_token])
        print(f"  [{step + len(generated) - 1:3d}] id={next_token:7d}  {dt_ms:7.1f}ms  -> {decoded!r}")

        if next_token == eos_id:
            print("[EOS reached]")
            break

    total_s = time.time() - t_prefill
    decode_s = time.time() - t_decode
    n_decode = len(generated)
    print(
        f"\n[Complete] {n_decode} tokens | "
        f"decode: {n_decode}/{max(decode_s,1e-9):.2f}s = {n_decode/max(decode_s,1e-9):.2f} tok/s | "
        f"total: {total_s:.1f}s"
    )

    full_text = tok.decode(prompt_ids + generated, skip_special_tokens=True)
    print("\n=== Output ===")
    print(full_text)


if __name__ == "__main__":
    main()
