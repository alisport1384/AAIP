"""Structure-aware Persian & bilingual Markdown/prose chunker.

Informed by Persian RAG benchmark findings (Persian-RAG-Academy & Medical-RAG 2025/2026):
1. Prepending the document title + hierarchical heading breadcrumb to every chunk lifts
   Persian retrieval MRR dramatically (0.66 -> 0.82) by curing section-title keyword blindness.
2. Markdown fenced code blocks and Markdown tables are preserved intact as atomic units
   so code syntax or table rows are never ripped in half.
3. Sentence-aware splitting respects Persian (`؟`, `.`, `!`, `؛`) and English boundaries
   with an overlapping tail so facts spanning chunk borders remain retrievable.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from aaip.rag.loaders import LoadedDocument

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^[ \t]*```")
# Split after Persian/English sentence endings while keeping punctuation attached
# and NOT splitting after numbered list prefixes like "1. ", "4. ", "۱۴. ".
_SENTENCE_SPLIT_RE = re.compile(r"(?:(?<=[^0-9۰-۹]\.)|(?<=[!\؟\?؛]))\s+")


@dataclass
class ChunkingConfig:
    """Tuning knobs for structure-aware Persian chunking."""

    max_chunk_chars: int = 650
    min_chunk_chars: int = 80
    overlap_chars: int = 100
    prepend_heading_context: bool = True


@dataclass
class DocumentChunk:
    """One retrievable chunk linking clean display text with heading-enriched index text."""

    chunk_id: str
    doc_id: str
    source: str
    title: str
    heading: str
    chunk_index: int
    text: str          # Clean prose/table text returned to user/LLM
    indexed_text: str  # Heading-enriched text fed into BM25 + Dense Embedder
    doc_type: str
    language: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source": self.source,
            "title": self.title,
            "heading": self.heading,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "indexed_text": self.indexed_text,
            "doc_type": self.doc_type,
            "language": self.language,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DocumentChunk:
        return cls(
            chunk_id=str(data["chunk_id"]),
            doc_id=str(data["doc_id"]),
            source=str(data["source"]),
            title=str(data.get("title", "")),
            heading=str(data.get("heading", "")),
            chunk_index=int(data.get("chunk_index", 0)),
            text=str(data["text"]),
            indexed_text=str(data.get("indexed_text", data["text"])),
            doc_type=str(data.get("doc_type", "txt")),
            language=str(data.get("language", "fa")),
            metadata=dict(data.get("metadata") or {}),
        )


def _split_into_sections(text: str, default_heading: str) -> list[tuple[str, list[str]]]:
    """Split text into `(heading_breadcrumb, atomic_blocks)` preserving code fences & tables."""
    lines = text.splitlines()
    heading_stack: list[tuple[int, str]] = []
    current_heading = default_heading
    sections: list[tuple[str, list[str]]] = []
    current_blocks: list[str] = []

    buf: list[str] = []
    in_fence = False
    in_table = False

    def _flush_buf() -> None:
        nonlocal buf
        joined = "\n".join(buf).strip()
        if joined:
            current_blocks.append(joined)
        buf = []

    def _flush_section() -> None:
        nonlocal current_blocks
        _flush_buf()
        if current_blocks:
            sections.append((current_heading, current_blocks))
            current_blocks = []

    for line in lines:
        if _FENCE_RE.match(line):
            if not in_fence:
                _flush_buf()
                in_fence = True
                in_table = False
                buf.append(line)
            else:
                buf.append(line)
                in_fence = False
                _flush_buf()
            continue

        if in_fence:
            buf.append(line)
            continue

        heading_m = _HEADING_RE.match(line)
        if heading_m:
            _flush_section()
            in_table = False
            level = len(heading_m.group(1))
            h_text = heading_m.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, h_text))
            current_heading = " > ".join(h for _, h in heading_stack)
            continue

        stripped = line.strip()
        is_table_line = stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2
        if is_table_line:
            if not in_table:
                _flush_buf()
                in_table = True
            buf.append(line)
            continue
        elif in_table:
            in_table = False
            _flush_buf()

        if not stripped:
            _flush_buf()
        else:
            buf.append(line)

    _flush_section()
    return sections


def _split_oversized_table(table_block: str, max_chars: int) -> list[str]:
    """Split a very large Markdown table strictly on row boundaries, repeating the header."""
    lines = [ln for ln in table_block.splitlines() if ln.strip()]
    if len(lines) <= 2:
        return [table_block]

    # Detect standard Markdown header + separator (`| --- | --- |`)
    sep_row = lines[1].strip()
    has_header = bool(re.match(r"^\|[\s:\-|]+\|$", sep_row))
    if has_header:
        header_lines = [lines[0], lines[1]]
        data_rows = lines[2:]
    else:
        header_lines = []
        data_rows = lines

    header_len = sum(len(h) + 1 for h in header_lines)
    chunks: list[str] = []
    cur_rows: list[str] = list(header_lines)
    cur_len = header_len

    for row in data_rows:
        add = len(row) + 1
        if len(cur_rows) > len(header_lines) and cur_len + add > max_chars:
            chunks.append("\n".join(cur_rows))
            cur_rows = list(header_lines) + [row]
            cur_len = header_len + add
        else:
            cur_rows.append(row)
            cur_len += add

    if len(cur_rows) > len(header_lines) or not chunks:
        chunks.append("\n".join(cur_rows))
    return chunks


def _split_oversized_code_fence(code_block: str, max_chars: int) -> list[str]:
    """Split a very large fenced code block strictly on line boundaries, keeping fences balanced."""
    lines = code_block.splitlines()
    if len(lines) <= 2:
        return [code_block]
    open_fence = lines[0]
    close_fence = lines[-1] if _FENCE_RE.match(lines[-1]) else "```"
    body_lines = lines[1:-1] if _FENCE_RE.match(lines[-1]) else lines[1:]

    chunks: list[str] = []
    cur: list[str] = []
    cur_len = len(open_fence) + len(close_fence) + 2
    for ln in body_lines:
        add = len(ln) + 1
        if cur and cur_len + add > max_chars:
            chunks.append("\n".join([open_fence, *cur, close_fence]))
            cur = [ln]
            cur_len = len(open_fence) + len(close_fence) + 2 + add
        else:
            cur.append(ln)
            cur_len += add
    if cur or not chunks:
        chunks.append("\n".join([open_fence, *cur, close_fence]))
    return chunks


def _split_long_block(block: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split an oversized block cleanly: row-by-row for tables, line-by-line for code, sentence-by-sentence for prose."""
    if len(block) <= max_chars:
        return [block]

    stripped = block.strip()
    if stripped.startswith("|"):
        if len(stripped) <= int(max_chars * 1.8):
            return [stripped]
        return _split_oversized_table(stripped, int(max_chars * 1.4))

    if stripped.startswith("```"):
        if len(stripped) <= int(max_chars * 2.2):
            return [stripped]
        return _split_oversized_code_fence(stripped, int(max_chars * 1.6))

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(stripped) if s.strip()]
    if len(sentences) <= 1:
        # Fallback: word-boundary split (never splits mid-word or corrupts UTF-8 / ZWNJ!)
        words = stripped.split()
        pieces: list[str] = []
        cur: list[str] = []
        cur_len = 0
        for w in words:
            add = len(w) + (1 if cur else 0)
            if cur and cur_len + add > max_chars:
                pieces.append(" ".join(cur))
                # Build word overlap tail
                tail: list[str] = []
                tail_len = 0
                for prev_w in reversed(cur):
                    if tail_len + len(prev_w) + 1 > overlap_chars:
                        break
                    tail.insert(0, prev_w)
                    tail_len += len(prev_w) + 1
                cur = tail + [w]
                cur_len = sum(len(x) for x in cur) + max(0, len(cur) - 1)
            else:
                cur.append(w)
                cur_len += add
        if cur:
            pieces.append(" ".join(cur))
        return pieces

    chunks: list[str] = []
    cur_sents: list[str] = []
    cur_len = 0
    for sent in sentences:
        if len(sent) > max_chars:
            if cur_sents:
                chunks.append(" ".join(cur_sents))
                cur_sents = []
                cur_len = 0
            chunks.extend(_split_long_block(sent, max_chars, overlap_chars))
            continue

        add = len(sent) + (1 if cur_sents else 0)
        if cur_sents and cur_len + add > max_chars:
            chunks.append(" ".join(cur_sents))
            # Keep trailing sentences up to overlap_chars
            tail_sents: list[str] = []
            tail_len = 0
            for prev_s in reversed(cur_sents):
                if tail_len + len(prev_s) + 1 > overlap_chars:
                    break
                tail_sents.insert(0, prev_s)
                tail_len += len(prev_s) + 1
            cur_sents = tail_sents + [sent]
            cur_len = sum(len(x) for x in cur_sents) + max(0, len(cur_sents) - 1)
        else:
            cur_sents.append(sent)
            cur_len += add

    if cur_sents:
        chunks.append(" ".join(cur_sents))
    return chunks


def chunk_document(
    doc: LoadedDocument,
    config: ChunkingConfig | None = None,
) -> list[DocumentChunk]:
    """Chunk a `LoadedDocument` into structure-aware, heading-enriched `DocumentChunk`s."""
    cfg = config or ChunkingConfig()
    if not doc.text.strip():
        return []

    sections = _split_into_sections(doc.text, default_heading=doc.title or doc.source)
    chunks: list[DocumentChunk] = []
    chunk_idx = 0

    for heading, blocks in sections:
        # Pack adjacent small blocks within the same section up to max_chunk_chars
        packed_texts: list[str] = []
        buf: list[str] = []
        buf_len = 0

        def _flush_packed() -> None:
            nonlocal buf, buf_len
            if buf:
                packed_texts.append("\n\n".join(buf))
                buf = []
                buf_len = 0

        for block in blocks:
            sub_blocks = _split_long_block(block, cfg.max_chunk_chars, cfg.overlap_chars)
            for sb in sub_blocks:
                add_len = len(sb) + (2 if buf else 0)
                if buf and buf_len + add_len > cfg.max_chunk_chars:
                    _flush_packed()
                buf.append(sb)
                buf_len += len(sb) + (2 if len(buf) > 1 else 0)
        _flush_packed()

        # Merge tiny trailing fragment into preceding chunk inside the same section if safe
        if (
            len(packed_texts) >= 2
            and len(packed_texts[-1]) < cfg.min_chunk_chars
            and len(packed_texts[-2]) + len(packed_texts[-1]) + 2 <= int(cfg.max_chunk_chars * 1.35)
        ):
            packed_texts[-2] = f"{packed_texts[-2]}\n\n{packed_texts[-1]}"
            packed_texts.pop()

        for text_body in packed_texts:
            clean_body = text_body.strip()
            if not clean_body:
                continue
            if cfg.prepend_heading_context:
                indexed = f"[منبع: {doc.source} | بخش: {heading}]\n{clean_body}"
            else:
                indexed = clean_body

            cid = hashlib.sha256(
                f"{doc.doc_id}:{chunk_idx}:{clean_body[:80]}".encode("utf-8")
            ).hexdigest()[:16]
            meta = dict(doc.metadata)
            meta.update({"heading": heading, "chunk_index": chunk_idx})

            chunks.append(
                DocumentChunk(
                    chunk_id=cid,
                    doc_id=doc.doc_id,
                    source=doc.source,
                    title=doc.title,
                    heading=heading,
                    chunk_index=chunk_idx,
                    text=clean_body,
                    indexed_text=indexed,
                    doc_type=doc.doc_type,
                    language=doc.language,
                    metadata=meta,
                )
            )
            chunk_idx += 1

    return chunks
