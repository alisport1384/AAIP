"""Persistent multi-turn conversation store separating UI thinking traces from prompt history.

Follows official Qwen multi-turn guidelines (Alibaba Cloud Model Studio 2026 & OpenWebUI #32466):
- Every assistant turn persists `thinking` (for collapsible display / auditing) AND
  clean `answer` separately.
- When building prompt payloads for subsequent turns, ONLY clean `answer` is sent back
  to the LLM (saving up to ~70% context tokens and avoiding thought-imitation loops).
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ChatTurn:
    """One user-assistant exchange inside a continuous conversation."""

    turn_id: int
    user_text: str
    assistant_answer: str
    assistant_thinking: str | None = None
    thinking_mode_used: bool = False
    thinking_truncated: bool = False
    created_at: str = field(default_factory=_utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChatTurn:
        return cls(
            turn_id=int(data["turn_id"]),
            user_text=str(data["user_text"]),
            assistant_answer=str(data["assistant_answer"]),
            assistant_thinking=data.get("assistant_thinking"),
            thinking_mode_used=bool(data.get("thinking_mode_used", False)),
            thinking_truncated=bool(data.get("thinking_truncated", False)),
            created_at=str(data.get("created_at", _utc_now_iso())),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class ChatSession:
    """Continuous multi-turn conversation state with rolling memory summary."""

    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    title: str = "گفتگوی جدید AAIP"
    language: str = "fa"
    default_mode: str = "auto"  # "auto" | "think" | "direct"
    memory_summary: str = ""
    summarized_up_to_turn: int = 0
    turns: list[ChatTurn] = field(default_factory=list)
    created_at: str = field(default_factory=_utc_now_iso)
    updated_at: str = field(default_factory=_utc_now_iso)

    def add_turn(
        self,
        *,
        user_text: str,
        assistant_answer: str,
        assistant_thinking: str | None = None,
        thinking_mode_used: bool = False,
        thinking_truncated: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> ChatTurn:
        turn = ChatTurn(
            turn_id=len(self.turns) + 1,
            user_text=user_text,
            assistant_answer=assistant_answer,
            assistant_thinking=assistant_thinking,
            thinking_mode_used=thinking_mode_used,
            thinking_truncated=thinking_truncated,
            metadata=dict(metadata or {}),
        )
        self.turns.append(turn)
        if len(self.turns) == 1 and self.title == "گفتگوی جدید AAIP":
            snippet = " ".join(user_text.split())[:60]
            self.title = snippet if snippet else self.title
        self.updated_at = _utc_now_iso()
        return turn

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "title": self.title,
            "language": self.language,
            "default_mode": self.default_mode,
            "memory_summary": self.memory_summary,
            "summarized_up_to_turn": self.summarized_up_to_turn,
            "turns": [t.to_dict() for t in self.turns],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChatSession:
        return cls(
            session_id=str(data["session_id"]),
            title=str(data.get("title", "گفتگوی جدید AAIP")),
            language=str(data.get("language", "fa")),
            default_mode=str(data.get("default_mode", "auto")),
            memory_summary=str(data.get("memory_summary", "")),
            summarized_up_to_turn=int(data.get("summarized_up_to_turn", 0)),
            turns=[ChatTurn.from_dict(t) for t in data.get("turns", [])],
            created_at=str(data.get("created_at", _utc_now_iso())),
            updated_at=str(data.get("updated_at", _utc_now_iso())),
        )


class SessionStore:
    """File-backed JSON persistence for continuous AAIP chat sessions."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    def _safe_path(self, session_id: str) -> Path:
        # Guard against path traversal counterexample (e.g. "../../etc/passwd")
        cleaned = "".join(ch for ch in session_id if ch.isalnum() or ch in ("-", "_"))
        if not cleaned or cleaned != session_id:
            raise ValueError(f"Invalid session_id: {session_id!r}")
        return self.root / f"{cleaned}.json"

    def save(self, session: ChatSession) -> Path:
        path = self._safe_path(session.session_id)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(session.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_path.replace(path)
        return path

    def load(self, session_id: str) -> ChatSession:
        path = self._safe_path(session_id)
        if not path.exists():
            raise FileNotFoundError(f"Session not found: {session_id!r}")
        data = json.loads(path.read_text(encoding="utf-8"))
        return ChatSession.from_dict(data)

    def list_sessions(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for path in sorted(self.root.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                items.append(
                    {
                        "session_id": data["session_id"],
                        "title": data.get("title", ""),
                        "num_turns": len(data.get("turns", [])),
                        "updated_at": data.get("updated_at", ""),
                    }
                )
            except (json.JSONDecodeError, KeyError):
                continue
        items.sort(key=lambda x: x["updated_at"], reverse=True)
        return items

    def delete(self, session_id: str) -> bool:
        path = self._safe_path(session_id)
        if path.exists():
            path.unlink()
            return True
        return False
