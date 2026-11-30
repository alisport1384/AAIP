"""Phase 2: SSRF-Protected Fit-Markdown Web & PDF Reader (`read_webpage`) with BM25 Focus Filter.

Implements the frozen Phase-0 `read_webpage(url, focus_query)` contract:
1. Strict SSRF protection on initial URL AND every redirect hop (`validate_ssrf_url` blocks
   127.0.0.0/8, 10/8, 172.16/12, 192.168/16, 169.254/16, ::1, ::ffff:127.0.0.1, file://, etc.).
2. Supports both HTML/plain-text pages AND PDF papers (e.g., `arXiv` PDFs via `pdftotext`,
   `pypdf`, or zero-dependency fallback).
3. Applies Okapi BM25 paragraph ranking against `focus_query` to emit compact Fit-Markdown
   capped at <= 6,000 characters (~85% context-window savings vs raw HTML).
4. Neutralizes embedded prompt-injection / ChatML / tag-escape attempts and wraps output
   inside `<untrusted_web_content source_id="S..." url="...">...</untrusted_web_content>`.
"""

from __future__ import annotations

import io
import math
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from html import unescape
from pathlib import Path
from typing import Any, Callable, Final
from urllib.parse import urljoin

import httpx

from aaip.data.persian_cleaner import normalize_persian_text
from aaip.rag.engine import sanitize_rag_chunk_text
from aaip.web.extractor import extract_article_from_html
from aaip.web.url_utils import SSRFBlockedError, validate_ssrf_url

MAX_READER_CHARS: Final[int] = 6000
MAX_DOWNLOAD_BYTES: Final[int] = 4 * 1024 * 1024  # 4 MiB cap (supports typical arXiv PDFs)
DEFAULT_READER_TIMEOUT_SEC: Final[float] = 10.0
DEFAULT_USER_AGENT: Final[str] = "AAIP-ReaderGateway/2.0 (+https://github.com/alisport1384/AAIP)"

_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9\u0600-\u06FF]+")
_UNTRUSTED_TAG_ESCAPE_RE: Final[re.Pattern[str]] = re.compile(
    r"</?untrusted_web_content[^>]*>", re.IGNORECASE
)


def _tokenize_bilingual(text: str) -> list[str]:
    norm = normalize_persian_text(text).lower()
    return [tok for tok in _TOKEN_RE.findall(norm) if len(tok) >= 2]


def extract_pdf_bytes_to_text(pdf_bytes: bytes) -> str:
    """Extract readable text from PDF bytes using `pdftotext`, `pypdf`, or lightweight fallback."""
    if not pdf_bytes:
        return ""

    # 1) Fast native poppler-utils `pdftotext` (preferred on Linux/32-bit/VPS)
    pdftotext_bin = shutil.which("pdftotext")
    if pdftotext_bin:
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=True) as tmp_pdf:
                tmp_pdf.write(pdf_bytes)
                tmp_pdf.flush()
                proc = subprocess.run(
                    [pdftotext_bin, "-layout", tmp_pdf.name, "-"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=8,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    return proc.stdout.strip()
        except Exception:
            pass

    # 2) Pure-Python `pypdf` if installed
    try:
        import pypdf  # type: ignore[import-not-found]

        reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
        pages = [(p.extract_text() or "").strip() for p in reader.pages[:40]]
        joined = "\n\n".join(p for p in pages if p)
        if joined.strip():
            return joined
    except Exception:
        pass

    # 3) Zero-dependency ASCII/UTF-8 text-operator fallback for minimal uncompressed PDFs
    decoded = pdf_bytes.decode("latin-1", errors="ignore")
    chunks = re.findall(r"\(([^()]{3,400})\)\s*Tj", decoded)
    if chunks:
        return "\n".join(c.replace(r"\(", "(").replace(r"\)", ")") for c in chunks)
    return ""


def bm25_fit_markdown(
    raw_text: str,
    focus_query: str,
    *,
    max_chars: int = MAX_READER_CHARS,
    k1: float = 1.5,
    b: float = 0.75,
) -> str:
    """Rank paragraphs with Okapi BM25 against `focus_query` and emit compact Fit-Markdown.

    Preserves the original reading order of the highest-relevance paragraphs and stays
    strictly within `max_chars` (default 6,000 chars).
    """
    cleaned = normalize_persian_text(unescape(raw_text or "")).strip()
    if not cleaned:
        return ""

    raw_paragraphs = [
        re.sub(r"[ \t]+", " ", p).strip()
        for p in re.split(r"\n{2,}", cleaned)
        if p.strip()
    ]
    # If text came as single-newline lines, group lines into ~350-char blocks
    if len(raw_paragraphs) <= 1 and len(cleaned) > max_chars:
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        grouped: list[str] = []
        buf: list[str] = []
        buf_len = 0
        for ln in lines:
            buf.append(ln)
            buf_len += len(ln)
            if buf_len >= 320:
                grouped.append(" ".join(buf))
                buf, buf_len = [], 0
        if buf:
            grouped.append(" ".join(buf))
        raw_paragraphs = grouped

    if len(cleaned) <= max_chars:
        return cleaned

    q_tokens = _tokenize_bilingual(focus_query)
    if not q_tokens:
        return cleaned[:max_chars].rstrip()

    doc_tokens = [_tokenize_bilingual(p) for p in raw_paragraphs]
    n_docs = len(doc_tokens)
    avgdl = sum(len(d) for d in doc_tokens) / max(1, n_docs)

    df: Counter[str] = Counter()
    for toks in doc_tokens:
        for t in set(toks):
            df[t] += 1

    scored: list[tuple[float, int]] = []
    for idx, toks in enumerate(doc_tokens):
        dl = len(toks)
        if dl == 0:
            scored.append((0.0, idx))
            continue
        tf = Counter(toks)
        score = 0.0
        for qt in q_tokens:
            freq = tf.get(qt, 0)
            if freq == 0:
                continue
            doc_freq = df.get(qt, 0)
            idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
            score += idf * ((freq * (k1 + 1.0)) / denom)
        # Small lead bias for paragraph 0 (title / abstract)
        if idx == 0:
            score += 0.15
        scored.append((score, idx))

    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    chosen_indices: list[int] = []
    used_chars = 0
    for _, idx in scored:
        para = raw_paragraphs[idx]
        add_len = len(para) + (2 if chosen_indices else 0)
        if used_chars + add_len <= max_chars:
            chosen_indices.append(idx)
            used_chars += add_len
        elif not chosen_indices:
            # First best paragraph itself exceeds max_chars -> slice cleanly
            return para[:max_chars].rstrip()

    chosen_indices.sort()
    return "\n\n".join(raw_paragraphs[i] for i in chosen_indices)[:max_chars].rstrip()


def quarantine_web_content(content: str, *, source_id: str, url: str) -> str:
    """Neutralize prompt-injection tags & wrap inside `<untrusted_web_content>`."""
    sanitized, _ = sanitize_rag_chunk_text(content)
    sanitized = _UNTRUSTED_TAG_ESCAPE_RE.sub("[untrusted-tag-removed]", sanitized)
    safe_url = url.replace('"', "%22")
    return f'<untrusted_web_content source_id="{source_id}" url="{safe_url}">\n{sanitized}\n</untrusted_web_content>'


def read_webpage_safe(
    url: str,
    focus_query: str,
    *,
    source_id: str = "S1",
    max_chars: int = MAX_READER_CHARS,
    timeout_sec: float = DEFAULT_READER_TIMEOUT_SEC,
    resolve_dns: bool = True,
    max_redirects: int = 5,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Fetch a webpage or PDF safely (SSRF-guarded), filter with BM25, and quarantine output."""
    try:
        current_url = validate_ssrf_url(url, resolve_dns=resolve_dns)
    except SSRFBlockedError as exc:
        return {
            "ok": False,
            "blocked": True,
            "error": f"SSRF Blocked: {exc}",
            "url": url,
            "content": "",
        }

    own_client = http_client is None
    client = http_client or httpx.Client(
        timeout=timeout_sec,
        follow_redirects=False,
        headers={"User-Agent": DEFAULT_USER_AGENT},
    )

    try:
        resp: httpx.Response | None = None
        for _ in range(max_redirects + 1):
            resp = client.get(current_url)
            if resp.status_code in {301, 302, 303, 307, 308} and resp.headers.get("location"):
                next_url = urljoin(current_url, resp.headers["location"])
                try:
                    current_url = validate_ssrf_url(next_url, resolve_dns=resolve_dns)
                except SSRFBlockedError as exc:
                    return {
                        "ok": False,
                        "blocked": True,
                        "error": f"SSRF Blocked on redirect: {exc}",
                        "url": next_url,
                        "content": "",
                    }
                continue
            break

        if resp is None:
            return {"ok": False, "blocked": False, "error": "No HTTP response.", "url": current_url, "content": ""}
        if resp.status_code >= 400:
            return {
                "ok": False,
                "blocked": False,
                "error": f"HTTP {resp.status_code} fetching {current_url}",
                "url": current_url,
                "content": "",
            }

        raw_bytes = resp.content[:MAX_DOWNLOAD_BYTES]
        ctype = (resp.headers.get("content-type") or "").lower()
        is_pdf = "application/pdf" in ctype or current_url.lower().endswith(".pdf") or raw_bytes.startswith(b"%PDF")

        if is_pdf:
            extracted_text = extract_pdf_bytes_to_text(raw_bytes)
            title = Path(current_url.split("?", 1)[0]).name or "PDF Document"
            content_kind = "pdf"
        elif "text/plain" in ctype or "text/markdown" in ctype:
            extracted_text = raw_bytes.decode("utf-8", errors="replace")
            title = current_url
            content_kind = "text"
        else:
            html_str = raw_bytes.decode(resp.encoding or "utf-8", errors="replace")
            page = extract_article_from_html(html_str, url=current_url, max_chars=200_000)
            extracted_text = page.text
            title = (page.title or current_url).strip()
            content_kind = "html"

        fit_md = bm25_fit_markdown(extracted_text, focus_query, max_chars=max_chars)
        quarantined = quarantine_web_content(fit_md, source_id=source_id, url=current_url)

        return {
            "ok": True,
            "blocked": False,
            "url": current_url,
            "title": title[:240],
            "content_kind": content_kind,
            "char_count": len(fit_md),
            "quarantined_content": quarantined,
        }
    except Exception as exc:
        return {
            "ok": False,
            "blocked": False,
            "error": f"Fetch error: {exc}",
            "url": current_url,
            "content": "",
        }
    finally:
        if own_client:
            client.close()


__all__ = [
    "MAX_READER_CHARS",
    "bm25_fit_markdown",
    "extract_pdf_bytes_to_text",
    "quarantine_web_content",
    "read_webpage_safe",
]
