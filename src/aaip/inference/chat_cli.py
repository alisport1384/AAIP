"""Interactive Continuous Multi-Turn Persian Chat CLI for AAIP.

Usage:
    # Chat with your merged AAIP Phase 1 model (bf16 or fp16)
    PYTHONPATH=src python -m aaip.inference.chat_cli --model outputs/aaip-phase1-merged-bf16

    # Chat with base model + LoRA adapter
    PYTHONPATH=src python -m aaip.inference.chat_cli \\
        --model Qwen/Qwen2.5-0.5B-Instruct \\
        --adapter outputs/phase1-qwen25-05b-lora

    # Resume a previous continuous session
    PYTHONPATH=src python -m aaip.inference.chat_cli \\
        --model outputs/aaip-phase1-merged-bf16 \\
        --session-id <SESSION_ID>

    # Zero-GPU offline smoke demo
    PYTHONPATH=src python -m aaip.inference.chat_cli --demo
"""

from __future__ import annotations

import argparse
from pathlib import Path

from aaip.inference.chat_engine import (
    AAIPChatEngine,
    ChatEngineConfig,
    HuggingFaceGenerationBackend,
    SamplingProfile,
)
from aaip.inference.session_store import ChatSession, SessionStore


class _OfflineDemoBackend:
    """Offline mock backend for smoke-testing CLI flow without downloading weights."""

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        sampling: SamplingProfile,
        prefill_prefix: str = "",
    ) -> str:
        last_user = messages[-1]["content"] if messages else ""
        if prefill_prefix or sampling.temperature >= 0.6:
            body = (
                "۱. پیام کاربر دریافت شد و پیوستگی نوبت‌های قبلی بررسی گردید.\n"
                "۲. چون حالت دمو فعال است، ساختار تفکر و پاسخ نهایی نمایش داده می‌شود."
            )
            prefix = "" if prefill_prefix else "<think>\n"
            return f"{prefix}{body}\n</think>\n\n[حالت دمو] پیام شما دریافت شد: «{last_user}»"
        return f"[حالت دمو - پاسخ مستقیم] پیام شما دریافت شد: «{last_user}»"


def _load_or_create_session(store: SessionStore, session_id: str | None) -> ChatSession:
    if session_id:
        try:
            return store.load(session_id)
        except FileNotFoundError:
            return ChatSession(session_id=session_id)
    return ChatSession()


def run_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="AAIP Continuous Multi-Turn Persian Deep-Thinking Chat CLI."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Merged AAIP model directory or Hugging Face model ID.",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default=None,
        help="Optional LoRA adapter directory to load onto --model.",
    )
    parser.add_argument(
        "--sessions-dir",
        type=str,
        default="outputs/chat_sessions",
        help="Directory to persist continuous multi-turn sessions.",
    )
    parser.add_argument(
        "--session-id",
        type=str,
        default=None,
        help="Optional session ID to resume a previous conversation.",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "think", "direct"],
        default="auto",
        help="Default reasoning mode (override per message with /think or /no_think).",
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=4096,
        help="Maximum outbound context window before rolling summarization.",
    )
    parser.add_argument(
        "--hide-thinking",
        action="store_true",
        help="Hide <think> trace in terminal (still persisted in session JSON).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run with offline mock backend (no GPU or model download required).",
    )
    parser.add_argument(
        "--once",
        type=str,
        default=None,
        help="Send a single message non-interactively and exit.",
    )
    args = parser.parse_args(argv)

    store = SessionStore(Path(args.sessions_dir))
    session = _load_or_create_session(store, args.session_id)
    session.default_mode = args.mode

    token_counter = None
    if args.demo:
        backend = _OfflineDemoBackend()
    else:
        hf_backend = HuggingFaceGenerationBackend(args.model, adapter_path=args.adapter)
        backend = hf_backend
        token_counter = hf_backend.count_tokens

    cfg = ChatEngineConfig(max_context_tokens=args.max_context_tokens)
    engine = AAIPChatEngine(backend, config=cfg, store=store, token_counter=token_counter)
    show_thinking = not args.hide_thinking

    if args.once:
        res = engine.reply(session, args.once)
        if show_thinking and res.thinking:
            print(f"[تفکر عمیق]\n{res.thinking}\n")
        print(f"[AAIP]\n{res.answer}")
        return 0

    print("=== گفتگوی پیوسته فارسی AAIP ===")
    print(f"شناسه گفتگو (Session ID): {session.session_id} | حالت پیش‌فرض: {session.default_mode}")
    print(
        "دستورات: /think یا /فکر (تفکر عمیق) | /no_think یا /مستقیم (پاسخ سریع) | "
        "/toggle_think (نمایش/مخفی تفکر) | /new (گفتگوی جدید) | /exit (خروج)\n"
    )

    while True:
        try:
            user_line = input("شما> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nخروج از گفتگوی AAIP.")
            break

        if not user_line:
            continue
        if user_line in {"/exit", "/quit", "خروج"}:
            print(f"گفتگو در {store.root / (session.session_id + '.json')} ذخیره شد.")
            break
        if user_line == "/toggle_think":
            show_thinking = not show_thinking
            print(f"نمایش تفکر عمیق: {'فعال' if show_thinking else 'غیرفعال'}")
            continue
        if user_line == "/new":
            session = ChatSession(default_mode=args.mode)
            print(f"گفتگوی جدید ساخته شد. Session ID: {session.session_id}")
            continue

        try:
            res = engine.reply(session, user_line)
        except ValueError as exc:
            print(f"[هشدار] {exc}")
            continue

        if show_thinking and res.thinking:
            print(f"\n[تفکر عمیق]\n{res.thinking}")
        print(f"\n[AAIP]\n{res.answer}")
        meta_bits = [
            f"نوبت {res.turn_id}",
            f"~{res.estimated_prompt_tokens} توکن",
            "تفکر عمیق" if res.thinking_mode_used else "مستقیم",
        ]
        if res.context_was_summarized:
            meta_bits.append("خلاصه‌سازی حافظه فعال شد")
        if res.thinking_truncated:
            meta_bits.append("هشدار: سقف طول خروجی")
        print(f"({ ' | '.join(meta_bits) })\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
