#!/usr/bin/env python3
"""Generate paper-ready metrics tables and figures for the NPU agent project."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


OUT_DIR = Path(__file__).resolve().parent


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_decode_modes(data: list[dict]) -> None:
    labels = [d["mode"] for d in data]
    vals = [d["decode_tps"] for d in data]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.bar(labels, vals, color=["#b23a48", "#f08a24", "#2a9d8f"])
    ax.set_title("Historical Decode Throughput by Execution Mode")
    ax.set_ylabel("Tokens/sec")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_decode_tps_modes.png", dpi=220)
    plt.close(fig)


def plot_prefill_compare(cpu_tps: float, npu_tps: float) -> None:
    labels = ["CPU prefill", "NPU prefill (M=128)"]
    vals = [cpu_tps, npu_tps]

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    bars = ax.bar(labels, vals, color=["#264653", "#2a9d8f"])
    ax.set_title("Historical Prefill Throughput")
    ax.set_ylabel("Tokens/sec")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_prefill_tps_cpu_vs_npu.png", dpi=220)
    plt.close(fig)


def plot_latency_breakdown(parts: dict[str, float]) -> None:
    labels = list(parts.keys())
    vals = [parts[k] for k in labels]

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    bars = ax.bar(labels, vals, color=["#e76f51", "#f4a261", "#2a9d8f"])
    ax.set_title("Per-Token Decode Latency Breakdown (Historical Profile)")
    ax.set_ylabel("Milliseconds/token")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f} ms", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_decode_latency_breakdown_ms.png", dpi=220)
    plt.close(fig)


def plot_memory_budget(memory: dict[str, float]) -> None:
    labels = ["Decoded model", "Conservative peak", "Available RAM"]
    vals = [memory["decoded_ram_gb"], memory["peak_ram_gb"], memory["available_ram_gb"]]

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    bars = ax.bar(labels, vals, color=["#457b9d", "#1d3557", "#2a9d8f"])
    ax.set_title("Runtime Memory Budget Snapshot")
    ax.set_ylabel("GB")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.1f} GB", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_memory_budget_gb.png", dpi=220)
    plt.close(fig)


def plot_current_snapshot(rows: list[dict]) -> None:
    labels = [f"{r['mode']}\n{r['prompt_class']}" for r in rows]
    prefill = [r["prefill_tps"] for r in rows]
    decode = [r["decode_tps"] for r in rows]

    x = list(range(len(rows)))
    width = 0.38

    fig, ax = plt.subplots(figsize=(10.4, 5.2))
    ax.bar([i - width / 2 for i in x], prefill, width=width, label="Prefill tok/s", color="#264653")
    ax.bar([i + width / 2 for i in x], decode, width=width, label="Decode tok/s", color="#e76f51")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Current Snapshot: qwen_run.py Throughput")
    ax.set_ylabel("Tokens/sec")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend()

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_current_snapshot_prefill_decode.png", dpi=220)
    plt.close(fig)


def main() -> None:
    # Historical figures from validated project profiling and presentation notes.
    historical = {
        "decode_modes_tps": [
            {"mode": "Strict NPU decode", "decode_tps": 1.6},
            {"mode": "Forced full-NPU path", "decode_tps": 6.5},
            {"mode": "Hybrid CPU+NPU", "decode_tps": 13.0},
        ],
        "prefill_tps": {
            "cpu": 117.0,
            "npu_m128": 14.0,
        },
        "decode_latency_ms": {
            "Matmul kernels": 54.0,
            "Logits projection": 16.0,
            "Other overhead": 6.9,
        },
    }

    # Current measured snapshot (May 2026) from qwen_run.py in this workspace.
    current_snapshot = [
        {
            "mode": "cpu",
            "prompt_class": "short",
            "prefill_tps": 10.4,
            "decode_tps": 4.50,
            "total_s": 5.7,
            "tokens_generated": 24,
        },
        {
            "mode": "hybrid-fallback",
            "prompt_class": "short",
            "prefill_tps": 5.3,
            "decode_tps": 5.83,
            "total_s": 4.9,
            "tokens_generated": 24,
        },
        {
            "mode": "cpu",
            "prompt_class": "long",
            "prefill_tps": 85.2,
            "decode_tps": 11.46,
            "total_s": 2.4,
            "tokens_generated": 24,
        },
        {
            "mode": "hybrid-fallback",
            "prompt_class": "long",
            "prefill_tps": 89.6,
            "decode_tps": 8.94,
            "total_s": 3.0,
            "tokens_generated": 24,
        },
    ]

    memory_budget = {
        "decoded_ram_gb": 3.0,
        "peak_ram_gb": 5.2,
        "available_ram_gb": 9.8,
    }

    payload = {
        "historical": historical,
        "current_snapshot": current_snapshot,
        "memory_budget": memory_budget,
        "notes": [
            "Current qwen_run path enables a hybrid fallback and may bypass strict NPU decode for M=1 matvec.",
            "Historical decode numbers reflect explicit profiling runs including strict NPU and forced-NPU experiments.",
            "Use historical chart for architectural bottleneck argument and current chart for reproducibility snapshot.",
        ],
    }

    save_json(OUT_DIR / "metrics_for_paper.json", payload)

    save_csv(
        OUT_DIR / "current_snapshot.csv",
        current_snapshot,
        fieldnames=["mode", "prompt_class", "prefill_tps", "decode_tps", "total_s", "tokens_generated"],
    )

    plot_decode_modes(historical["decode_modes_tps"])
    plot_prefill_compare(historical["prefill_tps"]["cpu"], historical["prefill_tps"]["npu_m128"])
    plot_latency_breakdown(historical["decode_latency_ms"])
    plot_memory_budget(memory_budget)
    plot_current_snapshot(current_snapshot)

    print("Generated:")
    print("- metrics_for_paper.json")
    print("- current_snapshot.csv")
    print("- fig_decode_tps_modes.png")
    print("- fig_prefill_tps_cpu_vs_npu.png")
    print("- fig_decode_latency_breakdown_ms.png")
    print("- fig_memory_budget_gb.png")
    print("- fig_current_snapshot_prefill_decode.png")


if __name__ == "__main__":
    main()
