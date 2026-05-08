#!/usr/bin/env python3
"""
Simple interactive chatbot demo built on top of qwen_run.py runtime.

Features:
- Multi-turn chat loop
- 15-word default system prompt
- Reuses loaded model state for speed
- Optional NPU manifest support
- /reset and /exit commands
"""

import argparse
import os
import re
import sys
import time

import numpy as np

from qwen_run import (
    DEFAULT_MODEL_ID,
    MAX_NPU_LOGITS_CHUNK,
    Qwen35Model,
    backend_matvec_is_cpu,
    check_gguf_memory,
    check_model_memory,
    load_qwen35_config,
    load_qwen35_config_from_gguf,
    make_npu_dispatcher,
    matvec_chunked,
    print_model_summary,
    resolve_gguf_path,
    resolve_model_dir,
    sample_token,
    _estimate_safetensors_memory,
)


def build_prompt_ids(tok, system_prompt, turns):
    # Use [User] and [Assistant] format with newline separators
    text = ""
    for role, content in turns:
        if role == "user":
            text += f"[User]: {content}\n"
        else:
            text += f"[Assistant]: {content}\n"
    
    text += "[Assistant]: "
    
    return tok.encode(text)


def run_prefill_for_prompt(model, token_ids):
    """Feed prompt tokens into model state and return next-token logits."""
    if not token_ids:
        raise ValueError("Prompt tokenization produced no tokens.")

    cfg = model.cfg
    use_batch_prefill = (
        len(token_ids) > 1
        and cfg.attention_variant == "qwen3"
        and all(lt == "full_attention" for lt in cfg.layer_types)
    )

    if use_batch_prefill:
        last_hidden = model.prefill_batch(token_ids)
        if model.matmul_backend is not None and not backend_matvec_is_cpu(model.matmul_backend):
            lm_head = model.w.get(model.cfg.lm_head_key)
            return matvec_chunked(last_hidden, lm_head, MAX_NPU_LOGITS_CHUNK, model.matmul_backend)
        return model.w.compute_logits(last_hidden, model.cfg.lm_head_key)

    for tid in token_ids[:-1]:
        _ = model.forward_token(tid, verbose=False)
    return model.forward_token(token_ids[-1], verbose=False)


def reset_model_state(model):
    model.pos = 0
    for li in model.full_attn_layers:
        k_cache, v_cache = model.kv_caches[li]
        k_cache.fill(0.0)
        v_cache.fill(0.0)
    for li in model.linear_layers:
        model.conv_states[li].fill(0.0)
        model.ssm_states[li].fill(0.0)


def main():
    parser = argparse.ArgumentParser(description="Interactive Qwen chatbot demo")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Hugging Face model id")
    parser.add_argument("--model-path", default=None, help="Local model directory")
    parser.add_argument("--cache-dir", default=None, help="Optional Hugging Face cache dir")
    parser.add_argument("--gguf-file", default=None, help="Optional GGUF filename")

    parser.add_argument("--npu-manifest", default="Qwen3-0.6B/.npu_artifacts/whole_array_manifest.json",
                        help="Path to whole_array manifest for NPU backend")
    parser.add_argument("--npu-min-batch", type=int, default=32,
                        help="Minimum batch (M) hint for NPU dispatcher")

    parser.add_argument("--max-new-tokens", type=int, default=40, help="Max tokens per assistant reply")
    parser.add_argument("--temperature", type=float, default=0.3, help="0 = greedy")
    parser.add_argument("--top-k", type=int, default=20, help="Top-K sampling")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-P sampling")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed")
    parser.add_argument("--force-load", action="store_true", help="Bypass RAM safety check")

    parser.add_argument(
        "--system-prompt",
        default="Be concise and helpful.",
        help="System prompt",
    )
    args = parser.parse_args()

    np.random.seed(args.seed)

    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("ERROR: pip install transformers")
        sys.exit(1)

    gguf_path = None
    if args.gguf_file:
        if args.model_path:
            config_dir = os.path.abspath(os.path.expanduser(args.model_path))
            raw = args.gguf_file
            gguf_path = raw if os.path.isabs(raw) else os.path.join(config_dir, raw)
        else:
            config_dir, gguf_path = resolve_gguf_path(args.model_id, args.gguf_file, args.cache_dir)
        if not os.path.isfile(gguf_path):
            print(f"ERROR: GGUF file not found: {gguf_path}")
            sys.exit(1)
        model_dir = None
    else:
        config_dir = resolve_model_dir(
            model_id=args.model_id,
            model_path=args.model_path,
            cache_dir=args.cache_dir,
            download_weights=True,
        )
        model_dir = config_dir

    if gguf_path:
        cfg_json = os.path.join(config_dir, "config.json")
        if os.path.exists(cfg_json):
            cfg = load_qwen35_config(config_dir, args.model_id)
        else:
            tmp_reader = __import__("qwen_run").GGUFReader(gguf_path)
            cfg = load_qwen35_config_from_gguf(tmp_reader, args.model_id)
            tmp_reader.close()
        check_gguf_memory(gguf_path, force_load=args.force_load)
    else:
        cfg = load_qwen35_config(config_dir, args.model_id)
        check_model_memory(
            _estimate_safetensors_memory(config_dir),
            "safetensors model",
            force_load=args.force_load,
        )

    print_model_summary(cfg)

    tok = AutoTokenizer.from_pretrained(config_dir, trust_remote_code=True)
    eos_id = tok.eos_token_id

    matmul_backend = None
    if args.npu_manifest:
        manifest = os.path.abspath(os.path.expanduser(args.npu_manifest))
        if os.path.exists(manifest):
            matmul_backend = make_npu_dispatcher(manifest, min_npu_m=args.npu_min_batch)
            print(f"[NPU] Enabled manifest backend: {manifest}")
        else:
            print(f"[NPU] Manifest not found, using CPU only: {manifest}")

    max_seq = 8192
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

    print("\n=== Chat Demo Ready ===")
    print("Type your message and press Enter.")
    print("Commands: /reset to clear chat, /exit to quit")

    turns = []

    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_text:
            continue
        if user_text.lower() in {"/exit", "exit", "quit", "/quit"}:
            print("Exiting.")
            break
        if user_text.lower() == "/reset":
            turns.clear()
            reset_model_state(model)
            print("Conversation reset.")
            continue

        turns.append(("user", user_text))

        prompt_ids = build_prompt_ids(tok, args.system_prompt, turns)

        reset_model_state(model)
        t0 = time.time()
        logits = run_prefill_for_prompt(model, prompt_ids)

        generated = []
        for step in range(args.max_new_tokens):
            next_token = sample_token(logits, args.temperature, args.top_k, args.top_p)
            if next_token == eos_id:
                break
            generated.append(next_token)
            logits = model.forward_token(next_token, verbose=False)

        reply = tok.decode(generated, skip_special_tokens=True).strip() if generated else ""
        
        # Remove thinking tags
        reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL)
        reply = reply.replace("<think>", "").replace("</think>", "").strip()
        
        if not reply:
            reply = "I am here. Please ask me anything."

        dt = time.time() - t0
        rate = len(generated) / max(dt, 1e-9)
        print(f"Assistant: {reply}")
        print(f"[stats] tokens={len(generated)}  time={dt:.2f}s  tok/s={rate:.2f}")


if __name__ == "__main__":
    main()
