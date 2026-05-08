#!/usr/bin/env python3
"""Whole-array NPU GEMM backend driven by the existing working matrix multiplication example.

Two backends are provided:
  - PyXrtNpuMatmul / PyXrtNpuDispatcher  (preferred): uses pyxrt in-process, persistent device/context/BOs
  - WholeArrayNpuMatmul / WholeArrayNpuDispatcher (fallback): subprocess-based, one launch per GEMM
"""

from __future__ import annotations

import os
import re
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# bf16 helpers
# ---------------------------------------------------------------------------

def _try_import_pyxrt():
    """Return pyxrt module or None if unavailable."""
    _XRT_PYTHON = "/opt/xilinx/xrt/python"
    if _XRT_PYTHON not in sys.path:
        sys.path.insert(0, _XRT_PYTHON)
    try:
        import pyxrt  # type: ignore
        return pyxrt
    except ImportError:
        return None


def float32_to_bf16_payload(arr: np.ndarray) -> np.ndarray:
    arr_f32 = np.asarray(arr, dtype=np.float32)
    return (arr_f32.view(np.uint32) >> 16).astype(np.uint16)


def bf16_payload_to_float32(arr: np.ndarray) -> np.ndarray:
    return (np.asarray(arr, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


@dataclass
class WholeArrayNpuConfig:
    exe_path: Path
    xclbin_path: Path
    instr_path: Path
    kernel_name: str = "MLIR_AIE"
    padded_m: int = 128
    verbosity: int = 0
    input_dtype: str = "bf16"
    output_dtype: str = "f32"
    b_col_major: bool = False
    c_col_major: bool = False


class WholeArrayNpuMatmul:
    def __init__(self, cfg: WholeArrayNpuConfig):
        self.cfg = cfg
        for path in (cfg.exe_path, cfg.xclbin_path, cfg.instr_path):
            if not Path(path).exists():
                raise FileNotFoundError(f"Required NPU artifact not found: {path}")
        self.fixed_shape = self._infer_fixed_shape(cfg.xclbin_path)
        if self.fixed_shape is not None:
            self.cfg.padded_m = self.fixed_shape[0]
        elif cfg.padded_m <= 0:
            raise ValueError("padded_m must be positive")

    @staticmethod
    def _infer_fixed_shape(xclbin_path: Path) -> tuple[int, int, int] | None:
        match = re.search(r"(?:final_|trace_)(\d+)x(\d+)x(\d+)_", xclbin_path.name)
        if not match:
            return None
        return tuple(int(match.group(i)) for i in range(1, 4))

    def _write_matrix(self, path: Path, arr: np.ndarray, dtype_name: str) -> None:
        if dtype_name == "bf16":
            payload = float32_to_bf16_payload(arr)
            payload.tofile(path)
            return
        if dtype_name == "f32":
            np.asarray(arr, dtype=np.float32).tofile(path)
            return
        raise ValueError(f"Unsupported dtype for NPU IO: {dtype_name}")

    def _read_matrix(self, path: Path, shape: tuple[int, int], dtype_name: str) -> np.ndarray:
        if dtype_name == "bf16":
            payload = np.fromfile(path, dtype=np.uint16).reshape(shape)
            return bf16_payload_to_float32(payload)
        if dtype_name == "f32":
            return np.fromfile(path, dtype=np.float32).reshape(shape)
        raise ValueError(f"Unsupported dtype for NPU IO: {dtype_name}")

    def matmul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError(f"Expected 2D matrices, got {a.ndim}D and {b.ndim}D")
        m, k = a.shape
        kb, n = b.shape
        if k != kb:
            raise ValueError(f"Shape mismatch: {a.shape} x {b.shape}")
        if m > self.cfg.padded_m:
            raise ValueError(f"Matrix A has {m} rows, exceeds padded_m={self.cfg.padded_m}")
        if self.fixed_shape is not None:
            fixed_m, fixed_k, fixed_n = self.fixed_shape
            if self.cfg.padded_m != fixed_m or k != fixed_k or n != fixed_n:
                raise ValueError(
                    "Requested GEMM shape "
                    f"({self.cfg.padded_m}, {k}, {n}) does not match the compiled xclbin shape "
                    f"({fixed_m}, {fixed_k}, {fixed_n}). Build a matching whole_array bitstream for this layer shape."
                )

        a_pad = np.zeros((self.cfg.padded_m, k), dtype=np.float32)
        a_pad[:m, :] = a

        with tempfile.TemporaryDirectory(prefix="whole_array_npu_") as tmp_dir:
            tmp = Path(tmp_dir)
            a_path = tmp / "a.bin"
            b_path = tmp / "b.bin"
            c_path = tmp / "c.bin"

            self._write_matrix(a_path, a_pad, self.cfg.input_dtype)
            self._write_matrix(b_path, b, self.cfg.input_dtype)

            cmd = [
                str(self.cfg.exe_path),
                "-x",
                str(self.cfg.xclbin_path),
                "-i",
                str(self.cfg.instr_path),
                "-k",
                self.cfg.kernel_name,
                "-M",
                str(self.cfg.padded_m),
                "-K",
                str(k),
                "-N",
                str(n),
                "-v",
                str(self.cfg.verbosity),
                "--iters",
                "1",
                "--warmup",
                "0",
                "--verify=false",
                "--a_file",
                str(a_path),
                "--b_file",
                str(b_path),
                "--out_file",
                str(c_path),
                "--b_col_maj",
                "1" if self.cfg.b_col_major else "0",
                "--c_col_maj",
                "1" if self.cfg.c_col_major else "0",
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            c = self._read_matrix(c_path, (self.cfg.padded_m, n), self.cfg.output_dtype)
            return c[:m, :]

    def matvec(self, x: np.ndarray, w_t: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32).reshape(1, -1)
        out = self.matmul(x, w_t)
        return out[0]


class WholeArrayNpuDispatcher:
    def __init__(self, manifest_path: str | Path):
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"NPU manifest not found: {self.manifest_path}")
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.entries = dict(self.manifest.get("entries", {}))
        self.cache: dict[str, WholeArrayNpuMatmul] = {}
        self.matvec_uses_cpu = False
        if not self.entries:
            raise RuntimeError(f"NPU manifest contains no entries: {self.manifest_path}")

    def _shape_key(self, padded_m: int, k: int, n: int) -> str:
        return f"{padded_m}x{k}x{n}"

    def _get_backend(self, padded_m: int, k: int, n: int) -> WholeArrayNpuMatmul:
        shape_key = self._shape_key(padded_m, k, n)
        if shape_key not in self.entries:
            available = ", ".join(sorted(self.entries)[:12])
            raise KeyError(
                f"No NPU xclbin entry for shape {shape_key}. Available shapes start with: {available}"
            )
        if shape_key not in self.cache:
            entry = self.entries[shape_key]
            self.cache[shape_key] = WholeArrayNpuMatmul(
                WholeArrayNpuConfig(
                    exe_path=Path(entry["exe"]),
                    xclbin_path=Path(entry["xclbin"]),
                    instr_path=Path(entry["instr"]),
                    kernel_name=entry.get("kernel_name", "MLIR_AIE"),
                    padded_m=int(entry.get("padded_m", padded_m)),
                    output_dtype=entry.get("output_dtype", "f32"),
                )
            )
        return self.cache[shape_key]

    def matmul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError(f"Expected 2D matrices, got {a.ndim}D and {b.ndim}D")
        m, k = a.shape
        kb, n = b.shape
        if k != kb:
            raise ValueError(f"Shape mismatch: {a.shape} x {b.shape}")
        padded_m = max(m, int(self.manifest.get("padded_m", 128)))
        return self._get_backend(padded_m, k, n).matmul(a, b)

    def matvec(self, x: np.ndarray, w_t: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32).reshape(1, -1)
        return self.matmul(x, w_t)[0]


# =============================================================================
# PyXrt in-process backend (fast path)
# =============================================================================

class _PyXrtShapeCtx:
    """Holds XRT kernel + persistent BOs for one (xclbin, shape) combination."""

    def __init__(self, pyxrt, device, xclbin_path: Path, instr_path: Path,
                 padded_m: int, k: int, n: int, output_dtype: str,
                 kernel_name: str = "MLIR_AIE"):
        self.pyxrt = pyxrt
        self.padded_m = padded_m
        self.k = k
        self.n = n
        self.output_dtype = output_dtype
        self.device = device
        # Maps a stable weight cache key -> bo_b: each unique weight is uploaded once and kept on device.
        self._b_bos: dict[tuple, object] = {}
        self._b_bytes = int(k * n * 2)  # bf16

        # Load xclbin and create hw_context
        xclbin_obj = pyxrt.xclbin(str(xclbin_path))
        device.register_xclbin(xclbin_obj)
        self.context = pyxrt.hw_context(device, xclbin_obj.get_uuid())
        self.kernel = pyxrt.kernel(self.context, kernel_name)

        # Load instruction binary (static — only synced once)
        instr_raw = np.frombuffer(Path(instr_path).read_bytes(), dtype=np.uint32)
        self.instr_size = len(instr_raw)
        self.bo_instr = pyxrt.bo(
            device, int(self.instr_size * 4),
            pyxrt.bo.cacheable, self.kernel.group_id(1)
        )
        instr_mv = self.bo_instr.map()
        np.frombuffer(instr_mv, dtype=np.uint8)[:] = instr_raw.view(np.uint8)
        self.bo_instr.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

        # Allocate A / C / scratch buffers (B gets one BO per unique weight)
        a_bytes = int(padded_m * k * 2)   # bf16 = 2 bytes/elem
        out_elem_bytes = 4 if output_dtype == "f32" else 2
        c_bytes = int(padded_m * n * out_elem_bytes)

        self.bo_a    = pyxrt.bo(device, a_bytes, pyxrt.bo.host_only, self.kernel.group_id(3))
        self.bo_c    = pyxrt.bo(device, c_bytes, pyxrt.bo.host_only, self.kernel.group_id(5))
        self.bo_tmp  = pyxrt.bo(device, 4,       pyxrt.bo.host_only, self.kernel.group_id(6))
        self.bo_trace= pyxrt.bo(device, 4,       pyxrt.bo.host_only, self.kernel.group_id(7))

        # Map views for zero-copy writes
        self._a_mv = np.frombuffer(self.bo_a.map(), dtype=np.uint8)
        self._c_mv = np.frombuffer(self.bo_c.map(), dtype=np.uint8)

        # Zero out output
        self._c_mv[:] = 0
        self.bo_c.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

    def _get_or_upload_b(self, b_bf16: np.ndarray, b_cache_key: tuple):
        """Return a bo_b for this weight.  Uploads once per unique weight pointer."""
        if b_cache_key not in self._b_bos:
            bo_b = self.pyxrt.bo(self.device, self._b_bytes,
                                 self.pyxrt.bo.host_only, self.kernel.group_id(4))
            b_mv = np.frombuffer(bo_b.map(), dtype=np.uint8)
            b_mv[:] = b_bf16.view(np.uint8).flatten()
            bo_b.sync(self.pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
            self._b_bos[b_cache_key] = bo_b
        return self._b_bos[b_cache_key]

    def run(self, a_bf16: np.ndarray, b_bf16: np.ndarray, b_cache_key: tuple) -> np.ndarray:
        """Execute the matmul kernel.  a_bf16 and b_bf16 must be uint16 bf16 payloads.
        B is only synced to device on first encounter of each unique weight pointer."""
        pyxrt = self.pyxrt

        # Upload A (activation — changes every token; tiny: 1×K×2B)
        a_bytes = a_bf16.view(np.uint8).flatten()
        self._a_mv[: len(a_bytes)] = a_bytes
        self.bo_a.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

        # Get/upload B weight (only transferred once per unique weight pointer)
        bo_b = self._get_or_upload_b(b_bf16, b_cache_key)

        # Execute kernel
        run = self.kernel(3, self.bo_instr, self.instr_size,
                          self.bo_a, bo_b, self.bo_c,
                          self.bo_tmp, self.bo_trace)
        state = run.wait()
        if int(state) != int(pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED):
            raise RuntimeError(f"NPU kernel failed with state: {state}")

        # Read output
        self.bo_c.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        if self.output_dtype == "f32":
            c = np.frombuffer(self._c_mv, dtype=np.float32).reshape(self.padded_m, self.n).copy()
        else:
            c_u16 = np.frombuffer(self._c_mv, dtype=np.uint16).reshape(self.padded_m, self.n).copy()
            c = (c_u16.astype(np.uint32) << 16).view(np.float32)
        return c


class _PyXrtSession:
    """Singleton: one xrt.device shared across all shape contexts."""
    _instance: Optional["_PyXrtSession"] = None

    def __init__(self):
        self.pyxrt = _try_import_pyxrt()
        if self.pyxrt is None:
            raise ImportError("pyxrt not found. Install XRT or use the subprocess backend.")
        self.device = self.pyxrt.device(0)
        self._shape_ctxs: dict[tuple, _PyXrtShapeCtx] = {}

    @classmethod
    def get(cls) -> "_PyXrtSession":
        if cls._instance is None:
            cls._instance = _PyXrtSession()
        return cls._instance

    def get_shape_ctx(self, xclbin_path: Path, instr_path: Path,
                      padded_m: int, k: int, n: int, output_dtype: str,
                      kernel_name: str = "MLIR_AIE") -> _PyXrtShapeCtx:
        key = (str(xclbin_path), padded_m, k, n, output_dtype)
        if key not in self._shape_ctxs:
            self._shape_ctxs[key] = _PyXrtShapeCtx(
                self.pyxrt, self.device, xclbin_path, instr_path,
                padded_m, k, n, output_dtype, kernel_name,
            )
        return self._shape_ctxs[key]


class PyXrtNpuMatmul:
    """In-process NPU GEMM executor using pyxrt.  Keeps device+context+BOs alive across calls.

    This is ~100-500× faster than the subprocess backend because:
      - No process spawn overhead
      - No file I/O for matrices
      - Device and xclbin loaded once
      - B (weight) matrix cached on device — only re-uploaded when the weight pointer changes
    """

    def __init__(self, cfg: "WholeArrayNpuConfig"):
        self.cfg = cfg
        for path in (cfg.xclbin_path, cfg.instr_path):
            if not Path(path).exists():
                raise FileNotFoundError(f"Required NPU artifact not found: {path}")
        self._fixed_shape = WholeArrayNpuMatmul._infer_fixed_shape(cfg.xclbin_path)
        if self._fixed_shape is not None:
            self.cfg.padded_m = self._fixed_shape[0]
        self._session = _PyXrtSession.get()
        # Cache host-side converted BF16 payloads keyed by weight storage identity.
        self._b_bf16_cache: dict[tuple, np.ndarray] = {}

    def _ctx(self, k: int, n: int) -> _PyXrtShapeCtx:
        return self._session.get_shape_ctx(
            Path(self.cfg.xclbin_path),
            Path(self.cfg.instr_path),
            self.cfg.padded_m, k, n,
            self.cfg.output_dtype,
            self.cfg.kernel_name,
        )

    def matmul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a = np.ascontiguousarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        m, k = a.shape
        _kb, n = b.shape

        # Pad A rows to padded_m
        if m < self.cfg.padded_m:
            a_pad = np.zeros((self.cfg.padded_m, k), dtype=np.float32)
            a_pad[:m] = a
            a = a_pad

        a_bf16 = float32_to_bf16_payload(a)   # (padded_m, k) uint16
        # Build a stable cache key for B that distinguishes different transpose/slice views.
        b_base = b.base if b.base is not None else b
        b_cache_key = (
            int(b_base.ctypes.data),
            int(b.shape[0]),
            int(b.shape[1]),
            int(b.strides[0]),
            int(b.strides[1]),
        )

        if b_cache_key in self._b_bf16_cache:
            b_bf16 = self._b_bf16_cache[b_cache_key]
        else:
            b_contig = np.ascontiguousarray(b, dtype=np.float32)
            b_bf16 = float32_to_bf16_payload(b_contig)   # (k, n) uint16
            self._b_bf16_cache[b_cache_key] = b_bf16

        ctx = self._ctx(k, n)
        c = ctx.run(a_bf16, b_bf16, b_cache_key)
        return c[:m]

    def matvec(self, x: np.ndarray, w_t: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32).reshape(1, -1)
        return self.matmul(x, w_t)[0]


class PyXrtNpuDispatcher:
    """Shape-dispatching NPU GEMM backend using in-process pyxrt.

    Drop-in replacement for WholeArrayNpuDispatcher that is dramatically faster
    because the XRT device, contexts, and buffers are persistent across calls.

    For M < min_npu_m the CPU numpy path is used since the kernel launch latency
    (~15ms) exceeds the CPU compute time for small batch sizes.
    """

    def __init__(self, manifest_path: str | Path, min_npu_m: int = 32):
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"NPU manifest not found: {self.manifest_path}")
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.entries = dict(self.manifest.get("entries", {}))
        if not self.entries:
            raise RuntimeError(f"NPU manifest contains no entries: {self.manifest_path}")
        self._cache: dict[str, PyXrtNpuMatmul] = {}
        self.min_npu_m = min_npu_m
        # Decode path uses matvec (M=1). Keep this on CPU because launch latency
        # dominates kernel compute time.
        self.matvec_uses_cpu = True

    def _shape_key(self, padded_m: int, k: int, n: int) -> str:
        return f"{padded_m}x{k}x{n}"

    def _get_backend(self, padded_m: int, k: int, n: int) -> PyXrtNpuMatmul:
        key = self._shape_key(padded_m, k, n)
        if key not in self.entries:
            available = ", ".join(sorted(self.entries)[:12])
            raise KeyError(
                f"No NPU xclbin entry for shape {key}. Available: {available}"
            )
        if key not in self._cache:
            entry = self.entries[key]
            self._cache[key] = PyXrtNpuMatmul(
                WholeArrayNpuConfig(
                    exe_path=Path(entry["exe"]),
                    xclbin_path=Path(entry["xclbin"]),
                    instr_path=Path(entry["instr"]),
                    kernel_name=entry.get("kernel_name", "MLIR_AIE"),
                    padded_m=int(entry.get("padded_m", padded_m)),
                    output_dtype=entry.get("output_dtype", "f32"),
                )
            )
        return self._cache[key]

    def matmul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        m, k = a.shape
        _kb, n = b.shape
        # CPU fallback for small batch sizes (NPU launch latency >> CPU compute time)
        if m < self.min_npu_m:
            return a @ b

        # Build artifacts are generated for a fixed padded_m (typically 128).
        # For larger M, split rows into chunks to avoid requiring many M-specific xclbins.
        base_padded_m = int(self.manifest.get("padded_m", 128))
        if m <= base_padded_m:
            return self._get_backend(base_padded_m, k, n).matmul(a, b)

        out_parts = []
        for start in range(0, m, base_padded_m):
            stop = min(start + base_padded_m, m)
            chunk = a[start:stop]
            out_parts.append(self._get_backend(base_padded_m, k, n).matmul(chunk, b))
        return np.concatenate(out_parts, axis=0)

    def matvec(self, x: np.ndarray, w_t: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32).reshape(1, -1)
        # For M=1 decode, launch overhead dominates; keep CPU fast-path.
        return (x @ w_t)[0]

    def matmul_force_npu(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Run matmul on NPU regardless of min_npu_m threshold.

        Useful for selective offload of large GEMMs (e.g., logits projection)
        while preserving CPU fast-path for small decode-time GEMMs.
        """
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        m, k = a.shape
        _kb, n = b.shape
        base_padded_m = int(self.manifest.get("padded_m", 128))
        if m <= base_padded_m:
            return self._get_backend(base_padded_m, k, n).matmul(a, b)

        out_parts = []
        for start in range(0, m, base_padded_m):
            stop = min(start + base_padded_m, m)
            chunk = a[start:stop]
            out_parts.append(self._get_backend(base_padded_m, k, n).matmul(chunk, b))
        return np.concatenate(out_parts, axis=0)


def make_npu_dispatcher(manifest_path: str | Path,
                        min_npu_m: int = 32) -> "PyXrtNpuDispatcher | WholeArrayNpuDispatcher":
    """Return the best available dispatcher for the given manifest.

    Tries PyXrtNpuDispatcher (fast, in-process) first; falls back to the
    subprocess-based WholeArrayNpuDispatcher if pyxrt is not available.

    Args:
        manifest_path: Path to the whole_array_manifest.json file.
        min_npu_m: Minimum M (batch rows) to dispatch to NPU. For M below this
                   threshold, the CPU path is used instead. Default 32.
    """
    if _try_import_pyxrt() is not None:
        try:
            disp = PyXrtNpuDispatcher(manifest_path, min_npu_m=min_npu_m)
            print(f"[NPU] Using fast in-process pyxrt backend (min_npu_m={min_npu_m}).")
            return disp
        except Exception as e:
            print(f"[NPU] pyxrt backend init failed ({e}), falling back to subprocess backend.")
    return WholeArrayNpuDispatcher(manifest_path)
