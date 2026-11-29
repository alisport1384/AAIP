"""Multi-format Persian & bilingual document loaders for AAIP Deep Hybrid RAG.

Supports `.md`, `.txt`, `.json`, `.jsonl`, `.pdf` (optional `pypdf`), and `.docx`
(optional `python-docx`), with automatic language detection, Persian NFKC/Arabic-form
repair, and SHA-256 content fingerprinting for duplicate rejection.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from aaip.data.persian_cleaner import normalize_persian_text

SUPPORTED_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {".md", ".markdown", ".txt", ".json", ".jsonl", ".pdf", ".docx"}
)

_PERSIAN_CHAR_RE = re.compile(r"[\u0621-\u064a\u067e\u0686\u0698\u06a9\u06af\u06cc]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")


@dataclass
class LoadedDocument:
    """Normalized document ready for structure-aware Persian chunking."""

    doc_id: str
    source: str
    title: str
    text: str
    doc_type: str
    language: str
    content_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)


def detect_document_language(text: str) -> str:
    """Detect whether a document is primarily Persian (`fa`), English (`en`), or bilingual (`bi`)."""
    fa_count = len(_PERSIAN_CHAR_RE.findall(text))
    en_count = len(_LATIN_CHAR_RE.findall(text))
    total = fa_count + en_count
    if total == 0:
        return "fa"
    fa_ratio = fa_count / total
    if fa_ratio >= 0.60:
        return "fa"
    if fa_ratio <= 0.15:
        return "en"
    return "bi"


def _repair_pdf_persian_text(raw: str) -> str:
    """Apply NFKC + Persian normalization to repair presentation forms common in Persian PDFs."""
    # Compatibility decomposition converts Arabic Presentation Forms-A/B (FB50-FEFF) to standard letters
    repaired = unicodedata.normalize("NFKC", raw or "")
    return normalize_persian_text(repaired)


def _extract_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()[:120]
        if stripped and not stripped.startswith("```"):
            return stripped[:100]
    return fallback


def _load_pdf(path: Path) -> tuple[str, dict[str, Any]]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(
            f"Cannot read PDF {path.name}: install `pypdf` (`pip install pypdf`)."
        ) from exc

    reader = PdfReader(str(path))
    pages: list[str] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        txt = _repair_pdf_persian_text(page.extract_text() or "")
        if txt:
            pages.append(f"## صفحه {page_idx}\n{txt}")
    return "\n\n".join(pages), {"num_pages": len(reader.pages)}


def _load_docx(path: Path) -> tuple[str, dict[str, Any]]:
    try:
        import docx
    except ImportError as exc:
        raise ImportError(
            f"Cannot read DOCX {path.name}: install `python-docx` (`pip install python-docx`)."
        ) from exc

    doc = docx.Document(str(path))
    parts: list[str] = []
    for para in doc.paragraphs:
        txt = normalize_persian_text(para.text)
        if not txt:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if "heading 1" in style_name:
            parts.append(f"# {txt}")
        elif "heading 2" in style_name:
            parts.append(f"## {txt}")
        elif "heading 3" in style_name:
            parts.append(f"### {txt}")
        else:
            parts.append(txt)

    for table in doc.tables:
        table_lines: list[str] = []
        for row_idx, row in enumerate(table.rows):
            cells = [
                normalize_persian_text(c.text).replace("\n", " ").replace("|", "\\|")
                for c in row.cells
            ]
            table_lines.append("| " + " | ".join(cells) + " |")
            if row_idx == 0:
                table_lines.append("| " + " | ".join(["---"] * len(cells)) + " |")
        if table_lines:
            parts.append("\n".join(table_lines))

    return "\n\n".join(parts), {"num_paragraphs": len(doc.paragraphs), "num_tables": len(doc.tables)}


def _load_json_or_jsonl(path: Path) -> str:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        blocks: list[str] = []
        for idx, line in enumerate(lines, start=1):
            obj = json.loads(line)
            if isinstance(obj, dict) and "text" in obj:
                title = obj.get("title") or f"رکورد {idx}"
                blocks.append(f"## {title}\n{obj['text']}")
            else:
                blocks.append(json.dumps(obj, ensure_ascii=False))
        return normalize_persian_text("\n\n".join(blocks))

    obj = json.loads(raw)
    if isinstance(obj, dict) and "text" in obj:
        return normalize_persian_text(str(obj["text"]))
    return normalize_persian_text(json.dumps(obj, ensure_ascii=False, indent=2))


def load_document(
    path: str | Path,
    *,
    source_label: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> LoadedDocument:
    """Load and normalize a single document into a `LoadedDocument`."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Document not found: {p}")

    ext = p.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported document extension {ext!r} for {p.name}")

    meta: dict[str, Any] = dict(extra_metadata or {})
    if ext == ".pdf":
        text, pdf_meta = _load_pdf(p)
        meta.update(pdf_meta)
        doc_type = "pdf"
    elif ext == ".docx":
        text, docx_meta = _load_docx(p)
        meta.update(docx_meta)
        doc_type = "docx"
    elif ext in {".json", ".jsonl"}:
        text = _load_json_or_jsonl(p)
        doc_type = ext.lstrip(".")
    else:
        raw_text = p.read_text(encoding="utf-8-sig")
        text = normalize_persian_text(raw_text)
        doc_type = "md" if ext in {".md", ".markdown"} else "txt"

    source = source_label or p.name
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    doc_id = hashlib.sha256(f"{source}:{content_hash[:16]}".encode("utf-8")).hexdigest()[:16]
    language = detect_document_language(text)
    title = _extract_title(text, fallback=p.stem)
    meta.update({"source": source, "doc_type": doc_type, "language": language, "title": title})

    return LoadedDocument(
        doc_id=doc_id,
        source=source,
        title=title,
        text=text,
        doc_type=doc_type,
        language=language,
        content_hash=content_hash,
        metadata=meta,
    )


def load_directory(
    root_dir: str | Path,
    *,
    recursive: bool = True,
    extensions: set[str] | None = None,
) -> list[LoadedDocument]:
    """Load all supported documents from a directory with content-hash deduplication."""
    root = Path(root_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Directory not found: {root}")

    allowed = {e.lower() for e in (extensions or SUPPORTED_EXTENSIONS)}
    pattern = "**/*" if recursive else "*"
    docs: list[LoadedDocument] = []
    seen_hashes: set[str] = set()

    for file_path in sorted(root.glob(pattern)):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in allowed:
            continue
        # Skip hidden / cache directories
        if any(part.startswith(".") or part == "__pycache__" for part in file_path.relative_to(root).parts):
            continue
        rel_source = str(file_path.relative_to(root))
        doc = load_document(file_path, source_label=rel_source)
        if not doc.text.strip():
            continue
        if doc.content_hash in seen_hashes:
            continue
        seen_hashes.add(doc.content_hash)
        docs.append(doc)

    return docs
