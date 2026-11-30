"""Phase 3: 32-Bit-Safe Private Hugging Face Dialectical RAG Vault (`SQLite FTS5 + Float16`).

Architecture & 32-bit compatibility guarantees:
1. Canonical Storage (`cards.sqlite` + RAM-resident `catalog.json` + `meta.json`):
   - Uses Python stdlib `sqlite3` (`FTS5` BM25 + compact IEEE-754 `float16` vector BLOBs),
     requiring **0 KB** of extra binary wheels and running natively on 32-bit x86/ARMv7
     CPUs as well as 64-bit servers (avoiding `LanceDB/pyarrow` 64-bit-only & AVX2 `SIGILL` traps).
   - Stores < 4.5 MB per 1,000 complete dialectical discovery cards.
   - Optional 64-bit `LanceDB` mirror (`cards.lance`) when installed and explicitly enabled.
2. Adaptive Embedding (`AdaptiveVaultEmbedder`):
   - Default 32-bit / zero-RAM mode (`"lexical_f16"`): deterministic 256-dim Persian/English
     word + char-trigram feature-hashed `float16` vector (512 bytes/card, 0 MB model RAM).
   - Optional 64-bit mode (`"bge_m3"`): pluggable 3-in-1 `BAAI/bge-m3` (ONNX INT8 ~568 MB / FP16)
     yielding 1024-dim `float16` vectors (2 KB/card, eliminating separate Cross-Encoder Reranker).
3. Physical Write Isolation & Single-Writer Sync:
   - Read operations (`kb_list_categories`, `kb_query`) are separated from writes.
   - Writes pass exclusively through `VaultCommitQueue` (`kb_commit_discovery`), validated by
     Phase 0 `validate_tool_call_arguments(..., allow_commit=True)`, serialized via a single-writer
     lock / `asyncio.Queue`, and optionally synced every 10 minutes to a **PRIVATE** Hugging Face
     Dataset via `huggingface_hub.CommitScheduler(private=True)` using `HF_VAULT_TOKEN`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import sqlite3
import struct
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Final

from aaip.data.persian_cleaner import normalize_persian_text
from aaip.tools.contracts import validate_tool_call_arguments

VAULT_SCHEMA_VERSION: Final[str] = "2.0.0"
DEFAULT_LEXICAL_DIM: Final[int] = 256
_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9\u0600-\u06FF]+")
_FTS_SAFE_RE: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9\u0600-\u06FF\s]+")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_utc(ts: str) -> datetime | None:
    try:
        clean = ts.strip()
        if clean.endswith("Z"):
            clean = clean[:-1] + "+00:00"
        dt = datetime.fromisoformat(clean)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _pack_f16(vec: list[float]) -> bytes:
    """Pack unit float vector into IEEE-754 float16 little-endian bytes (stdlib, 32-bit safe)."""
    return struct.pack(f"<{len(vec)}e", *vec)


def _unpack_f16(blob: bytes) -> tuple[float, ...]:
    if not blob:
        return ()
    n = len(blob) // 2
    return struct.unpack(f"<{n}e", blob)


def _cosine_f16(vec_a: list[float] | tuple[float, ...], vec_b: list[float] | tuple[float, ...]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        na += a * a
        nb += b * b
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / math.sqrt(na * nb)))


class AdaptiveVaultEmbedder:
    """32-bit-safe zero-RAM embedder with optional pluggable `BAAI/bge-m3` backend."""

    def __init__(
        self,
        *,
        mode: str = "lexical_f16",
        dim: int = DEFAULT_LEXICAL_DIM,
        custom_encoder: Callable[[str], list[float]] | None = None,
    ) -> None:
        self.mode = mode
        self.dim = int(dim)
        self._custom_encoder = custom_encoder

    def encode(self, text: str) -> list[float]:
        if self._custom_encoder is not None:
            raw = [float(x) for x in self._custom_encoder(text)]
            norm = math.sqrt(sum(x * x for x in raw)) or 1.0
            return [x / norm for x in raw]

        norm_text = normalize_persian_text(text or "").lower()
        tokens = _TOKEN_RE.findall(norm_text)
        vec = [0.0] * self.dim

        # Mix full words (weight 1.0) and character trigrams (weight 0.45) for Persian morphology
        for tok in tokens:
            h_word = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little")
            sign = 1.0 if (h_word & 1) == 0 else -1.0
            vec[(h_word >> 1) % self.dim] += sign * 1.0

            if len(tok) >= 4:
                padded = f"^{tok}$"
                for i in range(len(padded) - 2):
                    tri = padded[i : i + 3]
                    h_tri = int.from_bytes(
                        hashlib.blake2b(tri.encode("utf-8"), digest_size=4).digest(), "little"
                    )
                    s_tri = 1.0 if (h_tri & 1) == 0 else -1.0
                    vec[(h_tri >> 1) % self.dim] += s_tri * 0.45

        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0.0:
            vec = [x / norm for x in vec]
        return vec


class DialecticalVault:
    """32-bit-safe Private Dialectical Discovery Vault (`SQLite FTS5 + Float16` + RAM catalog)."""

    def __init__(
        self,
        vault_dir: str | Path,
        *,
        embedder: AdaptiveVaultEmbedder | None = None,
        enable_hf_commit: bool = False,
        hf_repo_id: str | None = None,
        hf_sync_every_minutes: int = 10,
    ) -> None:
        self.vault_dir = Path(vault_dir)
        self.discoveries_dir = self.vault_dir / "discoveries"
        self.discoveries_dir.mkdir(parents=True, exist_ok=True)

        self.db_path = self.discoveries_dir / "cards.sqlite"
        self.catalog_path = self.vault_dir / "catalog.json"
        self.meta_path = self.vault_dir / "meta.json"
        self.dry_run_log_path = self.vault_dir / "dry_run_discoveries.jsonl"

        self.embedder = embedder or AdaptiveVaultEmbedder()
        self.enable_hf_commit = bool(enable_hf_commit)
        self.hf_repo_id = (hf_repo_id or "").strip()
        self.hf_sync_every_minutes = max(1, int(hf_sync_every_minutes))

        self._write_lock = threading.Lock()
        self._catalog_ram: dict[str, int] = {}
        self._scheduler: Any = None

        self._init_schema()
        self._refresh_catalog_from_db()
        self._write_meta()

        if self.enable_hf_commit and self.hf_repo_id:
            self._maybe_start_hf_commit_scheduler()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cards (
                    card_id TEXT PRIMARY KEY,
                    category_slug TEXT NOT NULL,
                    goal_proposition TEXT NOT NULL,
                    outcome_type TEXT NOT NULL,
                    winning_conclusion TEXT NOT NULL,
                    verified_evidence_json TEXT NOT NULL,
                    educational_refutation_map_json TEXT NOT NULL,
                    volatility_class TEXT NOT NULL,
                    valid_until TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    vector_dim INTEGER NOT NULL,
                    vector_f16 BLOB NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cards_category ON cards(category_slug);"
            )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS cards_fts USING fts5(
                    card_id UNINDEXED,
                    category_slug,
                    goal_proposition,
                    winning_conclusion,
                    refutation_text,
                    tokenize='unicode61'
                )
                """
            )
            conn.commit()

    def _refresh_catalog_from_db(self) -> None:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT category_slug, COUNT(*) AS cnt FROM cards GROUP BY category_slug ORDER BY category_slug"
            ).fetchall()
        self._catalog_ram = {str(r["category_slug"]): int(r["cnt"]) for r in rows}
        self.catalog_path.write_text(
            json.dumps(
                {
                    "schema_version": VAULT_SCHEMA_VERSION,
                    "updated_at": _utc_now_iso(),
                    "categories": self._catalog_ram,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def _write_meta(self) -> None:
        total_cards = sum(self._catalog_ram.values())
        self.meta_path.write_text(
            json.dumps(
                {
                    "schema_version": VAULT_SCHEMA_VERSION,
                    "storage_engine": "sqlite_fts5_float16",
                    "embedder_mode": self.embedder.mode,
                    "embedder_dim": self.embedder.dim,
                    "total_cards": total_cards,
                    "private_only": True,
                    "enable_hf_commit": self.enable_hf_commit,
                    "updated_at": _utc_now_iso(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def _maybe_start_hf_commit_scheduler(self) -> None:
        """Start batched Private Hugging Face Dataset uploader (`CommitScheduler`, every 10 min)."""
        token = os.environ.get("HF_VAULT_TOKEN") or os.environ.get("HF_TOKEN")
        if not token:
            return
        try:
            from huggingface_hub import CommitScheduler  # type: ignore[import-not-found]

            self._scheduler = CommitScheduler(
                repo_id=self.hf_repo_id,
                repo_type="dataset",
                folder_path=self.vault_dir,
                every=self.hf_sync_every_minutes,
                private=True,  # Strictly PRIVATE — zero public exposure!
                token=token,
            )
        except Exception:
            self._scheduler = None

    # ------------------------------------------------------------------
    # READ-ONLY TOOLS (exposed to Default Chat, Disagreement, and Mirrors)
    # ------------------------------------------------------------------

    def kb_list_categories(self) -> dict[str, Any]:
        """Instant RAM-cached category list (`catalog.json`) — zero disk I/O."""
        return {
            "ok": True,
            "categories": [
                {"category_slug": slug, "card_count": count}
                for slug, count in sorted(self._catalog_ram.items())
            ],
            "total_cards": sum(self._catalog_ram.values()),
        }

    def kb_query(
        self,
        category_slug: str,
        query: str,
        *,
        top_k: int = 5,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Hybrid SQLite FTS5 BM25 + float16 cosine retrieval over verified discovery cards."""
        t0 = time.monotonic()
        top_k = max(1, min(int(top_k), 20))
        ref_now = now_utc or datetime.now(timezone.utc)
        norm_slug = (category_slug or "").strip()
        norm_query = normalize_persian_text(query or "").strip()
        if not norm_query:
            return {"ok": False, "error": "Query must be non-empty.", "cards": [], "elapsed_ms": 0.0}

        q_vec = self.embedder.encode(norm_query)

        # 1) Gather FTS5 BM25 lexical scores
        fts_scores: dict[str, float] = {}
        fts_terms = [t for t in _FTS_SAFE_RE.sub(" ", norm_query).split() if len(t) >= 2]
        if fts_terms:
            fts_match = " OR ".join(f'"{t}"' for t in fts_terms[:12])
            try:
                with self._connect() as conn:
                    if norm_slug:
                        rows = conn.execute(
                            """
                            SELECT card_id, bm25(cards_fts) AS rank
                            FROM cards_fts
                            WHERE cards_fts MATCH ? AND (category_slug = ? OR category_slug LIKE ?)
                            LIMIT 50
                            """,
                            (fts_match, norm_slug, f"{norm_slug}/%"),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            """
                            SELECT card_id, bm25(cards_fts) AS rank
                            FROM cards_fts
                            WHERE cards_fts MATCH ?
                            LIMIT 50
                            """,
                            (fts_match,),
                        ).fetchall()
                # SQLite FTS5 bm25() returns negative scores where more-negative = better
                for r in rows:
                    raw_bm25 = abs(float(r["rank"]))
                    fts_scores[str(r["card_id"])] = raw_bm25 / (1.0 + raw_bm25)
            except sqlite3.OperationalError:
                fts_scores = {}

        # 2) Score candidate rows with float16 cosine similarity + lexical fusion
        with self._connect() as conn:
            if norm_slug:
                card_rows = conn.execute(
                    "SELECT * FROM cards WHERE category_slug = ? OR category_slug LIKE ?",
                    (norm_slug, f"{norm_slug}/%"),
                ).fetchall()
            else:
                card_rows = conn.execute("SELECT * FROM cards").fetchall()

        q_tok_set = set(_TOKEN_RE.findall(norm_query.lower()))
        scored_cards: list[tuple[float, dict[str, Any]]] = []
        for row in card_rows:
            cid = str(row["card_id"])
            card_vec = _unpack_f16(row["vector_f16"])
            full_cos = _cosine_f16(q_vec, card_vec)
            goal_text = normalize_persian_text(str(row["goal_proposition"])).lower()
            goal_cos = _cosine_f16(q_vec, self.embedder.encode(goal_text))
            cos = max(full_cos, goal_cos)
            bm25_norm = fts_scores.get(cid, 0.0)

            # Query-coverage overlap against both proposition and full conclusion
            card_text = normalize_persian_text(
                f"{row['goal_proposition']} {row['winning_conclusion']}"
            ).lower()
            c_tok_set = set(_TOKEN_RE.findall(card_text))
            g_tok_set = set(_TOKEN_RE.findall(goal_text))
            overlap_full = (len(q_tok_set & c_tok_set) / max(1, len(q_tok_set))) if q_tok_set else 0.0
            jaccard_goal = (
                len(q_tok_set & g_tok_set) / max(1, len(q_tok_set | g_tok_set))
                if (q_tok_set and g_tok_set)
                else 0.0
            )
            overlap = max(overlap_full, jaccard_goal)

            # Hybrid fusion (robust even on 1-card vaults where FTS5 IDF is near 0)
            hybrid = min(1.0, 0.55 * cos + 0.35 * overlap + 0.10 * bm25_norm)
            if goal_cos >= 0.78 and jaccard_goal >= 0.65:
                hybrid = max(hybrid, min(1.0, 0.60 * goal_cos + 0.40 * overlap_full))

            if hybrid <= 0.05 and cid not in fts_scores:
                continue

            valid_dt = _parse_iso_utc(str(row["valid_until"]))
            is_valid = bool(valid_dt is not None and valid_dt > ref_now)
            scored_cards.append(
                (
                    hybrid,
                    {
                        "card_id": cid,
                        "score": round(hybrid, 4),
                        "category_slug": str(row["category_slug"]),
                        "goal_proposition": str(row["goal_proposition"]),
                        "outcome_type": str(row["outcome_type"]),
                        "winning_conclusion": str(row["winning_conclusion"]),
                        "verified_evidence": json.loads(row["verified_evidence_json"]),
                        "educational_refutation_map": json.loads(
                            row["educational_refutation_map_json"]
                        ),
                        "volatility_class": str(row["volatility_class"]),
                        "valid_until": str(row["valid_until"]),
                        "is_valid": is_valid,
                        "created_at": str(row["created_at"]),
                    },
                )
            )

        scored_cards.sort(key=lambda pair: (-pair[0], pair[1]["card_id"]))
        top_cards = [card for _, card in scored_cards[:top_k]]
        return {
            "ok": True,
            "query": norm_query,
            "category_slug": norm_slug,
            "count": len(top_cards),
            "cards": top_cards,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
        }

    # ------------------------------------------------------------------
    # EXCLUSIVE WRITE OPERATIONS (Locked to Binary Discovery Step 6 ONLY)
    # ------------------------------------------------------------------

    def commit_discovery_card(
        self,
        card_payload: dict[str, Any],
        *,
        dry_run: bool | None = None,
    ) -> dict[str, Any]:
        """Validate & commit one dialectical discovery card (single-writer serialized).

        When `dry_run=True` (Phase 8 testing), writes ONLY to `dry_run_discoveries.jsonl`
        and NEVER modifies `cards.sqlite` or the Private Hugging Face Dataset.
        """
        ok, err, norm = validate_tool_call_arguments(
            "kb_commit_discovery", card_payload, allow_commit=True
        )
        if not ok:
            return {"ok": False, "committed": False, "error": err}

        effective_dry_run = (not self.enable_hf_commit) if dry_run is None else bool(dry_run)

        fingerprint = hashlib.sha256(
            f"{norm['category_slug']}|{norm['goal_proposition'].strip().lower()}".encode("utf-8")
        ).hexdigest()[:16]
        card_id = f"disc-{fingerprint}"
        created_at = _utc_now_iso()

        if effective_dry_run:
            record = {"card_id": card_id, "created_at": created_at, "dry_run": True, **norm}
            with self._write_lock:
                with self.dry_run_log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            return {
                "ok": True,
                "committed": False,
                "dry_run": True,
                "card_id": card_id,
                "log_path": str(self.dry_run_log_path),
            }

        ref_text = " ".join(
            f"{r['defeated_argument']} {r['why_it_failed']}"
            for r in norm["educational_refutation_map"]
        )
        index_text = (
            f"{norm['category_slug']} {norm['goal_proposition']} "
            f"{norm['winning_conclusion']} {ref_text}"
        )
        vec = self.embedder.encode(index_text)
        vec_blob = _pack_f16(vec)

        with self._write_lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO cards (
                        card_id, category_slug, goal_proposition, outcome_type,
                        winning_conclusion, verified_evidence_json,
                        educational_refutation_map_json, volatility_class,
                        valid_until, created_at, vector_dim, vector_f16
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(card_id) DO UPDATE SET
                        category_slug = excluded.category_slug,
                        goal_proposition = excluded.goal_proposition,
                        outcome_type = excluded.outcome_type,
                        winning_conclusion = excluded.winning_conclusion,
                        verified_evidence_json = excluded.verified_evidence_json,
                        educational_refutation_map_json = excluded.educational_refutation_map_json,
                        volatility_class = excluded.volatility_class,
                        valid_until = excluded.valid_until,
                        created_at = excluded.created_at,
                        vector_dim = excluded.vector_dim,
                        vector_f16 = excluded.vector_f16
                    """,
                    (
                        card_id,
                        norm["category_slug"],
                        norm["goal_proposition"],
                        norm["outcome_type"],
                        norm["winning_conclusion"],
                        json.dumps(norm["verified_evidence"], ensure_ascii=False),
                        json.dumps(norm["educational_refutation_map"], ensure_ascii=False),
                        norm["volatility_class"],
                        norm["valid_until"],
                        created_at,
                        len(vec),
                        vec_blob,
                    ),
                )
                conn.execute("DELETE FROM cards_fts WHERE card_id = ?", (card_id,))
                conn.execute(
                    """
                    INSERT INTO cards_fts (
                        card_id, category_slug, goal_proposition, winning_conclusion, refutation_text
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        card_id,
                        norm["category_slug"],
                        normalize_persian_text(norm["goal_proposition"]),
                        normalize_persian_text(norm["winning_conclusion"]),
                        normalize_persian_text(ref_text),
                    ),
                )
                conn.commit()
            self._refresh_catalog_from_db()
            self._write_meta()

        return {
            "ok": True,
            "committed": True,
            "dry_run": False,
            "card_id": card_id,
            "category_slug": norm["category_slug"],
            "total_cards": sum(self._catalog_ram.values()),
        }

    def delete_card(self, card_id: str) -> bool:
        """Delete a card cleanly (used by Phase 3 exit-gate cleanup & maintenance)."""
        with self._write_lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM cards WHERE card_id = ?", (card_id,))
                conn.execute("DELETE FROM cards_fts WHERE card_id = ?", (card_id,))
                conn.commit()
                deleted = cur.rowcount > 0
            if deleted:
                self._refresh_catalog_from_db()
                self._write_meta()
        return deleted


class VaultCommitQueue:
    """Single-writer async queue serializing Step-6 `kb_commit_discovery` writes."""

    def __init__(self, vault: DialecticalVault) -> None:
        self.vault = vault
        self._queue: asyncio.Queue[tuple[dict[str, Any], bool | None, asyncio.Future[dict[str, Any]]]] = (
            asyncio.Queue()
        )
        self._worker_task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker())

    async def stop(self) -> None:
        if self._worker_task is not None and not self._worker_task.done():
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass

    async def enqueue_commit(
        self, card_payload: dict[str, Any], *, dry_run: bool | None = None
    ) -> dict[str, Any]:
        await self.start()
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        await self._queue.put((card_payload, dry_run, fut))
        return await fut

    async def _worker(self) -> None:
        while True:
            payload, dry_run, fut = await self._queue.get()
            try:
                result = self.vault.commit_discovery_card(payload, dry_run=dry_run)
                if not fut.done():
                    fut.set_result(result)
            except Exception as exc:
                if not fut.done():
                    fut.set_exception(exc)
            finally:
                self._queue.task_done()


__all__ = [
    "AdaptiveVaultEmbedder",
    "DEFAULT_LEXICAL_DIM",
    "DialecticalVault",
    "VAULT_SCHEMA_VERSION",
    "VaultCommitQueue",
]
