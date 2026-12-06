

def test_replay_rejects_the_meta_commentary_and_loop_seeds():
    """Cycle 70b root cause, measured in runs #31/#32/#33.

    The eval returned 'برای پاسخ دقیق و مستند، ابزار مناسب را فراخوانی میکنم.' on GREETINGS
    (simple_direct_guard 20%) and once sampling entered a loop it echoed that line verbatim
    (no_repetition_loop 0.90, tool_contract_valid 0.90). It is AAIP's own routing plan sentence:
    in a NON-tool row it is contradictory supervision, so the replay must never contain it.
    """
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "replay_builder4", Path("scripts/aaip_build_persian_replay.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def row(messages, task="qa"):
        return {"messages": messages, "task": task, "qc_flags": []}

    keep = row([
        {"role": "user", "content": "پایتخت فرانسه کجاست؟"},
        {"role": "assistant", "content": "پایتخت فرانسه شهر پاریس است و بزرگترین شهر این کشور نیز به شمار می‌رود."},
    ])
    announcement = row([
        {"role": "user", "content": "پایتخت فرانسه کجاست؟"},
        {"role": "assistant", "content": "<think>\nبرای پاسخ دقیق و مستند، ابزار مناسب را فراخوانی می‌کنم.\n</think>\nپاریس."},
    ])
    double_think = row([
        {"role": "user", "content": "دو ضرب در سه چند است؟"},
        {"role": "assistant", "content": "<think>اول حساب می‌کنم.</think>\n<think>باز هم حساب می‌کنم.</think>\nشش."},
    ])
    looped = row([
        {"role": "user", "content": "یک جمله بنویس."},
        {"role": "assistant", "content": "این یک جملهٔ آزمایشی برای سنجش تکرار است. " * 6},
    ])

    kept, report = mod.build([keep, announcement, double_think, looped], max_rows=10, min_fa_ratio=0.35)
    assert len(kept) == 1, kept
    dropped = report["dropped"]
    assert dropped.get("tool_announcement_in_non_tool_row") == 1, dropped
    assert dropped.get("multiple_think_blocks") == 1, dropped
    assert dropped.get("repetition_loop") == 1, dropped
