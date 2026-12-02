#!/usr/bin/env python3
"""Local, fast reproduction of the Golden-250 routing probe (no llama.cpp needed).

Why: a hosted run costs 3+ hours per iteration, so every hypothesis about "why is
tool_routing 0%?" must be testable in minutes. This harness loads the *same* prompt, the *same*
system message and the *same* 5 frozen tool schemas that `golden_250_runner` sends to
llama-server, renders them through the *same* Qwen2.5 chat template, and samples with the
*same* greedy decoding - only the backend differs (transformers instead of GGUF/Q4_K_M).

Usage:
    python3 scripts/aaip_local_routing_probe.py --model-dir /path/to/base_or_merged \
        --limit 5 --max-new-tokens 384
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--bucket", default="multi_engine_and_bash")
    ap.add_argument("--show", type=int, default=1, help="print N raw generations")
    ap.add_argument("--system-prompt", default=None, help="override (test-only)")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from aaip.eval.golden_250_runner import EPISTEMIC_CORE_SYSTEM_PROMPT, load_golden_eval_250
    from aaip.tools.contracts import get_read_only_tools
    from aaip.training.hf_compat import load_tokenizer

    tok = load_tokenizer(args.model_dir, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=torch.float32)
    model.eval()

    tools = get_read_only_tools(include_ask_user=False)
    items = [i for i in load_golden_eval_250() if i["bucket"] == args.bucket][: args.limit]
    sys_prompt = args.system_prompt or EPISTEMIC_CORE_SYSTEM_PROMPT

    routed = 0
    for idx, item in enumerate(items, 1):
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": item["prompt"]},
        ]
        text = tok.apply_chat_template(
            msgs, tools=tools, add_generation_prompt=True, tokenize=False
        )
        ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            out = model.generate(
                ids,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.08,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        gen = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        calls = _TOOL_CALL_RE.findall(gen)
        routed += 1 if calls else 0
        print(f"[{idx}/{len(items)}] {item['id']} calls={len(calls)} chars={len(gen)}", flush=True)
        if idx <= args.show:
            print("-----RAW-----")
            print(gen[:1600])
            print("-----END-----")
    print(f"\nROUTING {routed}/{len(items)} = {routed / max(1, len(items)):.0%}")


if __name__ == "__main__":
    main()
