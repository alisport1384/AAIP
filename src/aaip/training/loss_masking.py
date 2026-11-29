"""Exact, version-proof assistant-only loss masking for Qwen2.5 ChatML SFT.

Why this exists (verified against 2025/2026 TRL & Qwen2.5 counterexamples):
1. `trl.DataCollatorForCompletionOnlyLM` was removed in modern TRL releases.
2. `SFTConfig(assistant_only_loss=True)` requires `{% generation %}` tags in the
   chat template, which `Qwen/Qwen2.5-0.5B-Instruct`'s official template lacks.
3. Naive delimiter searching for `<|im_start|>assistant\n` is vulnerable to user
   prompt injection (e.g., a user asking about ChatML syntax) and BPE boundary drift.

Solution:
- Render the exact Qwen2.5 ChatML string directly from `messages` while recording
  exact character spans `(start, end)` for every assistant turn's `{content}<|im_end|>`.
- Tokenize the full rendered conversation ONCE with `return_offsets_mapping=True`
  (zero BPE boundary drift, 100% immune to prompt injection, supports multi-turn!).
- Mask all non-assistant tokens (system, user, `<|im_start|>assistant\n`, trailing `\n`,
  and padding) to `-100`, while supervising all assistant tokens + `<|im_end|>`.
- Drop sequences longer than `max_length` rather than silently truncating off
  the closing `</think>` or final answer.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Final

IGNORE_INDEX: Final[int] = -100
IM_START: Final[str] = "<|im_start|>"
IM_END: Final[str] = "<|im_end|>"
DEFAULT_QWEN_SYSTEM: Final[str] = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def _format_qwen_tool_call_item(tool_call: dict[str, Any]) -> str:
    """Format one tool_call dict byte-for-byte identically to Qwen2.5's Jinja template."""
    fn = tool_call.get("function", tool_call)
    name = str(fn["name"])
    arguments = fn["arguments"]
    if isinstance(arguments, str):
        # Match Qwen2.5 `tojson`: parse stringified JSON dict if valid, else dump string
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            pass
    args_json = json.dumps(arguments, ensure_ascii=False)
    return f'<tool_call>\n{{"name": "{name}", "arguments": {args_json}}}\n</tool_call>'


def render_qwen_chatml_with_spans(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[str, list[tuple[int, int]]]:
    """Render official Qwen2.5 ChatML (Phase 1 & Phase 2 tools) with exact assistant spans.

    Matches `Qwen/Qwen2.5-0.5B-Instruct` `tokenizer_config.json` `chat_template` byte-for-byte:
    - Injects `<tools>...</tools>` inside the initial `system` block when `tools` is provided.
    - Supervises every `assistant` turn (prose, `<think>...</think>`, `<tool_call>...</tool_call>`,
      and closing `<|im_end|>`).
    - Groups consecutive `role == "tool"` messages into `<|im_start|>user\\n<tool_response>...`
      and masks 100% of `system`, `user`, and `tool` (`<tool_response>`) tokens to `-100` so
      the model NEVER learns to hallucinate tool responses.
    """
    if not messages:
        raise ValueError("messages must be a non-empty list.")

    chunks: list[str] = []
    assistant_spans: list[tuple[int, int]] = []
    cursor = 0

    # 1. System turn (with optional native Qwen2.5 `# Tools` block)
    start_idx = 0
    if messages[0].get("role") == "system":
        sys_body = str(messages[0].get("content", ""))
        start_idx = 1
    else:
        sys_body = DEFAULT_QWEN_SYSTEM

    if tools:
        tools_lines = "".join(f"\n{json.dumps(t, ensure_ascii=False)}" for t in tools)
        sys_chunk = (
            f"{IM_START}system\n{sys_body}"
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
            f"{tools_lines}\n</tools>\n\n"
            "For each function call, return a json object with function name and arguments within "
            "<tool_call></tool_call> XML tags:\n<tool_call>\n"
            '{"name": <function-name>, "arguments": <args-json-object>}\n'
            f"</tool_call>{IM_END}\n"
        )
    else:
        sys_chunk = f"{IM_START}system\n{sys_body}{IM_END}\n"

    chunks.append(sys_chunk)
    cursor += len(sys_chunk)

    # 2. Remaining conversation turns (`user`, `assistant`, `tool`, mid-conversation `system`)
    remaining = messages[start_idx:]
    total_rem = len(remaining)
    for rel_idx, msg in enumerate(remaining):
        role = msg.get("role")
        content = msg.get("content") or ""
        tool_calls = msg.get("tool_calls") or []

        if role not in {"user", "assistant", "system", "tool"}:
            raise ValueError(f"Unsupported role in Qwen2.5 ChatML rendering: {role!r}")

        if role == "assistant":
            prefix = f"{IM_START}assistant\n"
            chunks.append(prefix)
            cursor += len(prefix)

            parts: list[str] = []
            if content:
                parts.append(str(content))
            if tool_calls:
                for tc in tool_calls:
                    parts.append(_format_qwen_tool_call_item(tc))

            span_start = cursor
            body_and_eos = f"{chr(10).join(parts)}{IM_END}"
            chunks.append(body_and_eos)
            cursor += len(body_and_eos)
            span_end = cursor

            assistant_spans.append((span_start, span_end))
            chunks.append("\n")
            cursor += 1

        elif role == "tool":
            prev_is_tool = rel_idx > 0 and remaining[rel_idx - 1].get("role") == "tool"
            next_is_tool = (rel_idx + 1) < total_rem and remaining[rel_idx + 1].get("role") == "tool"

            piece = ""
            if not prev_is_tool:
                piece += f"{IM_START}user"
            piece += f"\n<tool_response>\n{content}\n</tool_response>"
            if not next_is_tool:
                piece += f"{IM_END}\n"

            chunks.append(piece)
            cursor += len(piece)

        else:
            turn = f"{IM_START}{role}\n{content}{IM_END}\n"
            chunks.append(turn)
            cursor += len(turn)

    if not assistant_spans:
        raise ValueError("Conversation contains no assistant turns to supervise.")

    return "".join(chunks), assistant_spans


def _overlaps_any_span(tok_start: int, tok_end: int, spans: list[tuple[int, int]]) -> bool:
    """Check whether token character range [tok_start, tok_end) overlaps an assistant span."""
    if tok_end <= tok_start:
        return False
    for s_start, s_end in spans:
        if tok_end > s_start and tok_start < s_end:
            return True
    return False


def _tokenize_with_prefix_fallback(
    full_text: str,
    spans: list[tuple[int, int]],
    tokenizer: Any,
) -> tuple[list[int], list[int]]:
    """Fallback alignment when a slow tokenizer does not support `return_offsets_mapping`."""
    encoded = tokenizer(full_text, add_special_tokens=False)
    input_ids: list[int] = list(encoded["input_ids"])
    labels: list[int] = [IGNORE_INDEX] * len(input_ids)

    # Map character boundaries to token indices by encoding exact prefixes.
    for s_start, s_end in spans:
        prefix_start_ids = tokenizer(full_text[:s_start], add_special_tokens=False)["input_ids"]
        prefix_end_ids = tokenizer(full_text[:s_end], add_special_tokens=False)["input_ids"]
        tok_start = len(prefix_start_ids)
        tok_end = min(len(prefix_end_ids), len(input_ids))
        for idx in range(tok_start, tok_end):
            labels[idx] = input_ids[idx]

    return input_ids, labels


def build_masked_example(
    messages: list[dict[str, Any]],
    tokenizer: Any,
    *,
    tools: list[dict[str, Any]] | None = None,
    max_length: int = 2048,
    verify_against_template: bool = False,
) -> dict[str, Any] | None:
    """Tokenize one conversation and mask all non-assistant tokens (`system`/`user`/`tool`) to `-100`.

    Returns None if the tokenized conversation exceeds `max_length` (never truncates
    the assistant's closing `</think>`, `<tool_call>`, or answer) or if zero tokens
    would be supervised.
    """
    full_text, assistant_spans = render_qwen_chatml_with_spans(messages, tools=tools)

    if verify_against_template and hasattr(tokenizer, "apply_chat_template"):
        tpl_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": False,
        }
        if tools:
            tpl_kwargs["tools"] = tools
        official_text = tokenizer.apply_chat_template(messages, **tpl_kwargs)
        if official_text != full_text:
            raise ValueError(
                "Rendered Qwen2.5 ChatML does not match tokenizer.apply_chat_template()! "
                "Refusing to train on misaligned chat format."
            )

    used_offsets = False
    try:
        encoded = tokenizer(
            full_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
        offsets = encoded.get("offset_mapping")
        if offsets is not None:
            input_ids = list(encoded["input_ids"])
            labels = [
                tok_id if _overlaps_any_span(int(s), int(e), assistant_spans) else IGNORE_INDEX
                for tok_id, (s, e) in zip(input_ids, offsets)
            ]
            # Counterexample guard: Fast Rust tokenizers (including Qwen2TokenizerFast)
            # may emit offset (0, 0) for added special tokens like `<|im_end|>`.
            # Ensure every `<|im_end|>` immediately closing a supervised assistant turn
            # is ALWAYS supervised so the model learns when to stop generating.
            eos_id = getattr(tokenizer, "eos_token_id", None)
            if eos_id is not None:
                for i in range(1, len(input_ids)):
                    if (
                        input_ids[i] == eos_id
                        and labels[i] == IGNORE_INDEX
                        and labels[i - 1] != IGNORE_INDEX
                    ):
                        labels[i] = input_ids[i]
            used_offsets = True
    except (NotImplementedError, TypeError, ValueError):
        used_offsets = False

    if not used_offsets:
        input_ids, labels = _tokenize_with_prefix_fallback(full_text, assistant_spans, tokenizer)

    if len(input_ids) > max_length:
        # Drop rather than truncating off the end of the assistant's reply or </think>.
        return None

    supervised_tokens = sum(1 for y in labels if y != IGNORE_INDEX)
    if supervised_tokens == 0:
        # Guard against all-(-100) labels which cause NaN cross-entropy loss.
        return None

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
        "num_tokens": len(input_ids),
        "supervised_tokens": supervised_tokens,
    }


def ensure_qwen_pad_token(tokenizer: Any) -> int:
    """Preserve Qwen2.5's distinct `<|endoftext|>` pad token (never collapse into `<|im_end|>`!)."""
    if tokenizer.pad_token is None:
        if "<|endoftext|>" in tokenizer.get_vocab():
            tokenizer.pad_token = "<|endoftext|>"
        else:
            tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer has no valid pad_token_id.")
    return int(tokenizer.pad_token_id)


@dataclass
class QwenSFTDataCollator:
    """Dynamic right-padding collator for pre-masked `input_ids` / `attention_mask` / `labels`."""

    pad_token_id: int
    label_pad_token_id: int = IGNORE_INDEX
    pad_to_multiple_of: int = 8
    return_tensors: str = "pt"  # "pt" | "list"

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        if not features:
            raise ValueError("Cannot collate an empty batch.")

        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of and self.pad_to_multiple_of > 1:
            rem = max_len % self.pad_to_multiple_of
            if rem != 0:
                max_len += self.pad_to_multiple_of - rem

        batch_input_ids: list[list[int]] = []
        batch_attention_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for feat in features:
            ids = list(feat["input_ids"])
            mask = list(feat.get("attention_mask", [1] * len(ids)))
            lbls = list(feat["labels"])
            pad_len = max_len - len(ids)

            batch_input_ids.append(ids + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(mask + [0] * pad_len)
            batch_labels.append(lbls + [self.label_pad_token_id] * pad_len)

        if self.return_tensors == "list":
            return {
                "input_ids": batch_input_ids,
                "attention_mask": batch_attention_mask,
                "labels": batch_labels,
            }

        import torch

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }
