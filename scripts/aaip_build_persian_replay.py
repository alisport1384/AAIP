#!/usr/bin/env python3
"""Build the AAIP Persian replay source from ONE audited, large, professional dataset.

Why this file exists (cycle 70)
-------------------------------
The replay source was previously pulled from `AliErfun/aaip: phase1_replay/train.jsonl` - a
private artifact produced by `amiralifirouzi/tiny-persian-sft-15k` at `config == "fa_replay"`.
That artifact was opaque: no reproducible recipe, no audit, and its upstream source is "other"
licensed with 56 downloads/month.

This script replaces it with a *measured*, reproducible build from a single professional
Persian dataset, `amiralifirouzi/Persian-SFT-102K` (`fa`, 84.6k rows), and writes the replay
JSONL at exactly the path the pipeline already reads:

    outputs/AAIP_Epistemic_CPU_v2/phase1_replay_hf/train.jsonl

Measured facts behind the choice (see docs/CYCLE58-REPORT-fa.md §21 for the full table):
  * 84.6k rows, apache-compatible "other" license, tasks: conversation / instruction / qa /
    reasoning / tool_calling; records are real `messages` lists (2..25 turns).
  * Native Persian (no NLLB machine translation, unlike FarsInstruct's p3_qa_translated).
  * `qc_flags` are already populated upstream (exact_dup_cross_source, contamination_permmlu,
    near_dup_conflict) -> we can drop the flagged 0.15% instead of guessing.

The 0.5B-model constraint that shapes the filter
------------------------------------------------
Qwen2.5-0.5B-Instruct's own chat template is bilingual Arabic/Persian:
    "أنت مساعد مفيد ومحترم..." / "تو یک دستیار مفید و محترم هستی..."
so replay is trained in TWO languages with one format: pure-Persian rows keep the Persian
template, and rows whose assistant answer is naturally mixed Persian + code/math/English
(coding and maths answers in this dataset average a Persian-ratio of 0.35-0.80) keep the
Arabic template. That keeps Persian ability AND the base model's native format.

Usage
-----
    python scripts/aaip_build_persian_replay.py                       # full build (needs network + HF)
    python scripts/aaip_build_persian_replay.py --limit 2000 --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = os.environ.get("AAIP_REPLAY_DATASET_ID", "amiralifirouzi/Persian-SFT-102K")
DATASET_CFG = os.environ.get("AAIP_REPLAY_DATASET_CFG", "fa")
DEFAULT_OUT = (
    Path(os.environ.get("AAIP_WORK_ROOT", REPO_ROOT / "outputs" / "AAIP_Epistemic_CPU_v2"))
    / "phase1_replay_hf"
    / "train.jsonl"
)

FA = re.compile(r"[\u0600-\u06FF]")
LATIN = re.compile(r"[A-Za-z]")
CJK = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")

SYSTEM_FA = (
    "تو AAIP هستی؛ دستیار پژوهشی فارسی دقیق و صادق. "
    "به فارسی روان، درست و مستند پاسخ بده و در گفتگوهای چندنوبتی پیوستگی را حفظ کن."
)
# Qwen2.5's own bilingual template (as shipped in tokenizer_config.json).
SYSTEM_AR = "أنت مساعد مفيد ومحترم. ستجيب على أسئلة المستخدم بدقة وأمانة."

TARGET_TASKS = {"conversation", "instruction", "qa", "reasoning", "finance_qa",
                "systemchat", "math", "coding"}
# Run #31 evidence: the upstream `tool_calling` rows (and any row that already contains a
# tool call) teach a FOREIGN format - the smoke gate came back with tool_contract_valid 0.92
# and simple_direct_guard 0% because the model learned to emit a call for every prompt and to
# emit malformed calls. AAIP's tool contract is taught exclusively by the 178 synthetic
# routing rows in the Phase-5 builder; the replay is for Persian fluency, nothing else.
TOOL_MARKERS = ("<tool_call>", "web_search(", "kb_query(", "read_webpage(", "ask_user(")


def log(msg: str) -> None:
    print(f"[replay] {msg}", flush=True)


CODE_BLOCK = re.compile(r"```.*?```", re.S)
INLINE_CODE = re.compile(r"`[^`\n]+`")
URL = re.compile(r"https?://\S+")
# Persian ratio is measured on PROSE only. A maths or coding answer legitimately contains
# English identifiers and numbers; counting those would label a native Persian answer as
# "mixed" and send it to the Arabic template. Strip code/URLs first, then measure.
PROSE_STRIP = (CODE_BLOCK, INLINE_CODE, URL)


def prose_ratio(text: str) -> float:
    """Share of *letters* in the prose that are Persian.

    Letters only (digits/punctuation excluded) and measured after stripping code and URLs:
    measured on 3,000 rows this gives p50=0.985, p05=0.808 - i.e. a Persian threshold of 0.80
    keeps 95.6% of a native Persian dataset instead of mislabeling maths as "mixed"."""
    for rx in PROSE_STRIP:
        text = rx.sub(" ", text)
    fa, la = len(FA.findall(text)), len(LATIN.findall(text))
    return fa / max(1, fa + la)


def fa_ratio(text: str) -> float:  # kept for the report: whole-text ratio
    return len(FA.findall(text)) / max(1, len(text))


def iter_rows(limit: int | None) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset  # lazy: unit tests must run without network

    ds = load_dataset(DATASET_ID, DATASET_CFG, split="train", streaming=True)
    seen = 0
    for row in ds:
        yield row
        seen += 1
        if limit and seen >= limit:
            return


def build(rows: Iterable[dict[str, Any]], *, max_rows: int, min_fa_ratio: float) -> tuple[list[dict], dict]:
    kept: list[dict] = []
    stats: Counter[str] = Counter()
    per_task: Counter[str] = Counter()
    per_lang: Counter[str] = Counter()
    dropped: Counter[str] = Counter()
    ratios: list[float] = []

    for row in rows:
        stats["seen"] += 1
        flags = row.get("qc_flags") or []
        if isinstance(flags, str):
            flags = [f for f in flags.split("|") if f]
        if flags:
            dropped["qc_flag:" + ",".join(sorted(map(str, flags)))] += 1
            continue

        task = str(row.get("task") or "unknown")
        msgs = row.get("messages") or []
        norm: list[dict[str, str]] = []
        for m in msgs:
            role = str(m.get("role") or "").strip()
            content = str(m.get("content") or "").strip()
            if role not in {"system", "user", "assistant"} or not content:
                continue
            norm.append({"role": role, "content": content})
        # strict alternation user -> assistant after an optional system turn
        if norm and norm[0]["role"] == "system":
            norm = norm[1:]
        if len(norm) < 2 or norm[0]["role"] != "user" or norm[-1]["role"] != "assistant":
            dropped["shape"] += 1
            continue
        if any(norm[i]["role"] == norm[i + 1]["role"] for i in range(len(norm) - 1)):
            dropped["no_alternation"] += 1
            continue

        asst = "\n".join(m["content"] for m in norm if m["role"] == "assistant")
        if CJK.search(asst):
            dropped["cjk"] += 1
            continue
        if asst.count("<think>") != asst.count("</think>"):
            dropped["think_imbalance"] += 1
            continue
        if task == "tool_calling" or any(mk in asst for mk in TOOL_MARKERS):
            dropped["foreign_tool_format"] += 1
            continue
        # Cycle 70b root cause (measured in runs #31/#32/#33, not guessed):
        # the replay answers were keeping the dataset's own meta-commentary template
        #   "برای پاسخ دقیق و مستند، ابزار مناسب را فراخوانی می‌کنم."
        # Because a 0.5B model copies the most frequent sentence it has seen, the eval came back
        # with that exact line on greetings (simple_direct_guard 20%) and, once sampling entered a
        # repetition loop, the same line was echoed verbatim - reported as no_repetition_loop 0.90
        # and tool_contract_valid 0.90. A tool-announcement sentence in a NON-tool row is
        # contradictory supervision: the row says "do not call a tool", the text says "I will".
        TOOL_ANNOUNCEMENTS = (
            "ابزار مناسب را فراخوانی",
            "ابزار مناسب را صدا",
            "به ابزار مراجعه",
            "از ابزار استفاده می‌کنم",
            "ابزار مورد نیاز را",
        )
        if not any(mk in asst for mk in TOOL_MARKERS):
            announcements = sum(asst.count(a) for a in TOOL_ANNOUNCEMENTS)
            if announcements:
                dropped["tool_announcement_in_non_tool_row"] += 1
                continue
        if asst.count("<think>") > 1:
            # two think blocks in one answer = the model later emits <think> twice and never
            # closes the second one (eval: think_balanced false, no_rep_loop false)
            dropped["multiple_think_blocks"] += 1
            continue

        ratio = prose_ratio(asst)
        ratios.append(ratio)
        if ratio < min_fa_ratio:
            dropped["not_persian"] += 1
            continue

        # A single answer must not repeat a 24-char tail three times: that is the seed of the
        # eval's `no_repetition_loop` failures.
        tail = asst[-24:]
        if len(asst) > 120 and tail and asst.count(tail) >= 3:
            dropped["repetition_loop"] += 1
            continue

        if task not in TARGET_TASKS:
            dropped["off_task:" + task] += 1
            continue

        # 0.80 on letters = a Persian answer with a few English terms; below that the answer is
        # genuinely bilingual (code/maths), and Qwen2.5's native Arabic template is the better
        # format for it.
        lang = "fa" if ratio >= 0.80 else "fa-bilingual"
        system = SYSTEM_FA if lang == "fa" else SYSTEM_AR
        kept.append({"messages": [{"role": "system", "content": system}, *norm]})
        per_task[task] += 1
        per_lang[lang] += 1
        if len(kept) >= max_rows:
            break

    ratios.sort()
    report = {
        "dataset": DATASET_ID,
        "config": DATASET_CFG,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seen": stats["seen"],
        "kept": len(kept),
        "per_task": dict(per_task.most_common()),
        "per_language": dict(per_lang),
        "dropped": dict(dropped.most_common()),
        "fa_ratio_median": round(ratios[len(ratios) // 2], 3) if ratios else None,
        "fa_ratio_p05": round(ratios[int(len(ratios) * 0.05)], 3) if ratios else None,
    }
    return kept, report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--max-rows", type=int, default=20000)
    ap.add_argument("--limit", type=int, default=None, help="scan at most N source rows")
    ap.add_argument("--min-fa-ratio", type=float, default=0.35)
    ap.add_argument("--dry-run", action="store_true", help="measure, print the report, write nothing")
    args = ap.parse_args()

    rows = iter_rows(args.limit)
    kept, report = build(rows, max_rows=args.max_rows, min_fa_ratio=args.min_fa_ratio)

    if not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as fh:
            for row in kept:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        report["written_to"] = str(args.out)
        report["bytes"] = args.out.stat().st_size
        (args.out.parent / "replay_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["kept"] else 2


if __name__ == "__main__":
    sys.exit(main())
