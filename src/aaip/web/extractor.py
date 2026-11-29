"""SSRF-safe web page fetcher and clean Persian/English main-content extractor.

Features:
- Manual redirect loop (`max_redirects=5`) re-validating SSRF rules at EVERY redirect hop
  so an open redirect on a public domain cannot bounce into `http://169.254.169.254/`.
- Streaming response cap (`max_bytes=1 MiB`) + content-type guard (`text/html`, `text/plain`).
- Optional `trafilatura` extraction with a zero-dependency hardened stdlib `HTMLParser`
  fallback that strips nav/header/footer/script/style/aside/form/svg chrome cleanly.
- Extracts title (`og:title` -> `<title>` -> `<h1>`), description, canonical URL, and
  ISO publication date (`JSON-LD datePublished`, `article:published_time`, `<time datetime>`).
- Applies Persian normalization (`normalize_persian_text`) and Phase-3 ChatML/`<tool_call>`
  prompt-injection neutralization (`sanitize_rag_chunk_text`).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from html import unescape
from html.parser import HTMLParser
from typing import Final
from urllib.parse import urljoin

import httpx

from aaip.data.persian_cleaner import normalize_persian_text
from aaip.rag.engine import sanitize_rag_chunk_text
from aaip.web.url_utils import SSRFBlockedError, canonicalize_url, validate_ssrf_url

DEFAULT_USER_AGENT: Final[str] = (
    "AAIP-WebFetcher/1.0 (+https://github.com/alisport1384/AAIP)"
)

_ALLOWED_CONTENT_TYPES: Final[tuple[str, ...]] = (
    "text/html",
    "application/xhtml+xml",
    "text/plain",
)

_SKIP_TAGS: Final[frozenset[str]] = frozenset(
    {
        "script",
        "style",
        "noscript",
        "nav",
        "header",
        "footer",
        "aside",
        "form",
        "svg",
        "iframe",
        "canvas",
        "button",
        "template",
    }
)

_BLOCK_TAGS: Final[frozenset[str]] = frozenset(
    {"p", "div", "article", "main", "section", "li", "h1", "h2", "h3", "h4", "blockquote", "tr", "br"}
)

_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")
_JSONLD_SCRIPT_RE = re.compile(
    r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
    re.IGNORECASE | re.DOTALL,
)


@dataclass
class ExtractedPage:
    """Clean, normalized, prompt-injection-sanitized web page content & metadata."""

    url: str
    canonical_url: str
    title: str
    description: str
    text: str
    published_at: str | None = None
    injection_sanitized: bool = False
    extractor: str = "stdlib"


class _CleanArticleHTMLParser(HTMLParser):
    """Zero-dependency HTML boilerplate stripper & metadata parser."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.h1_parts: list[str] = []
        self.og_title: str = ""
        self.description: str = ""
        self.canonical_link: str = ""
        self.published_at: str | None = None
        self.saw_control_tag = False

        self._in_title = False
        self._in_h1 = False
        self._skip_depth = 0
        self._article_depth = 0
        self._article_chunks: list[str] = []
        self._body_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        attr_map = {k.lower(): (v or "").strip() for k, v in attrs}

        if tag_l == "meta":
            prop = attr_map.get("property", "").lower()
            name = attr_map.get("name", "").lower()
            content = attr_map.get("content", "")
            if content:
                if prop == "og:title" and not self.og_title:
                    self.og_title = content
                elif (name == "description" or prop == "og:description") and not self.description:
                    self.description = content
                elif (
                    prop in {"article:published_time", "og:updated_time"}
                    or name in {"pubdate", "publishdate", "date", "dc.date", "dc.date.issued"}
                ) and not self.published_at:
                    m = _ISO_DATE_RE.search(content)
                    if m:
                        self.published_at = m.group(1)
            return

        if tag_l == "link":
            rel = attr_map.get("rel", "").lower()
            href = attr_map.get("href", "")
            if "canonical" in rel.split() and href and not self.canonical_link:
                self.canonical_link = href
            return

        if tag_l == "time" and not self.published_at:
            dt = attr_map.get("datetime", "")
            m = _ISO_DATE_RE.search(dt)
            if m:
                self.published_at = m.group(1)

        if tag_l in {"tool_call", "tool_response"}:
            self.saw_control_tag = True
            return

        if tag_l in _SKIP_TAGS:
            self._skip_depth += 1
            return

        if self._skip_depth > 0:
            return

        if tag_l == "title":
            self._in_title = True
        elif tag_l == "h1" and not self.h1_parts:
            self._in_h1 = True
        elif tag_l in {"article", "main"}:
            self._article_depth += 1

        if tag_l in _BLOCK_TAGS:
            if self._article_depth > 0:
                self._article_chunks.append("\n")
            self._body_chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l in _SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return

        if tag_l == "title":
            self._in_title = False
        elif tag_l == "h1":
            self._in_h1 = False
        elif tag_l in {"article", "main"} and self._article_depth > 0:
            self._article_depth -= 1

        if self._skip_depth == 0 and tag_l in _BLOCK_TAGS:
            if self._article_depth > 0:
                self._article_chunks.append("\n")
            self._body_chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
            return
        if self._in_h1:
            self.h1_parts.append(data)
        if not data or not data.strip():
            return
        # Collapse newlines/tabs without splitting adjacent inline fragments (e.g. `<` + `|im_start|>`)
        collapsed = re.sub(r"[\r\n\t]+", " ", data)
        if self._article_depth > 0:
            self._article_chunks.append(collapsed)
        self._body_chunks.append(collapsed)

    def best_text(self) -> str:
        raw_article = "".join(self._article_chunks)
        raw_body = "".join(self._body_chunks)
        chosen = raw_article if len(raw_article.strip()) >= 120 else raw_body
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in chosen.splitlines()]
        non_empty = [ln for ln in lines if ln]
        return "\n".join(non_empty)


def _extract_date_from_jsonld(html: str) -> str | None:
    """Extract ISO-8601 `datePublished` or `dateModified` from embedded JSON-LD blocks."""
    for match in _JSONLD_SCRIPT_RE.finditer(html):
        raw_json = match.group(1).strip()
        if not raw_json:
            continue
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError:
            continue

        stack = [parsed]
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                for key in ("datePublished", "dateModified", "uploadDate"):
                    val = node.get(key)
                    if isinstance(val, str):
                        m = _ISO_DATE_RE.search(val)
                        if m:
                            return m.group(1)
                for v in node.values():
                    if isinstance(v, (dict, list)):
                        stack.append(v)
            elif isinstance(node, list):
                stack.extend(node)
    return None


def extract_article_from_html(
    html: str,
    *,
    url: str,
    max_chars: int = 4000,
) -> ExtractedPage:
    """Extract clean normalized Persian/English article text + metadata from raw HTML."""
    parser = _CleanArticleHTMLParser()
    parser.feed(html or "")
    parser.close()

    published_at = parser.published_at or _extract_date_from_jsonld(html or "")

    title = (
        parser.og_title
        or "".join(parser.title_parts).strip()
        or "".join(parser.h1_parts).strip()
    )
    description = parser.description
    canon_href = parser.canonical_link
    canon_url = canonicalize_url(urljoin(url, canon_href)) if canon_href else canonicalize_url(url)

    extractor_used = "stdlib"
    extracted_body = ""
    try:
        import trafilatura  # type: ignore[import-not-found]

        traf_txt = trafilatura.extract(
            html,
            url=url,
            include_comments=False,
            favor_precision=True,
        )
        if traf_txt and len(traf_txt.strip()) >= 80:
            extracted_body = traf_txt.strip()
            extractor_used = "trafilatura"
    except ImportError:
        pass
    except Exception:
        pass

    if not extracted_body:
        extracted_body = parser.best_text()

    clean_title = normalize_persian_text(unescape(title))
    clean_desc = normalize_persian_text(unescape(description))
    clean_body = normalize_persian_text(unescape(extracted_body))
    if max_chars > 0 and len(clean_body) > max_chars:
        clean_body = clean_body[:max_chars].rsplit(" ", 1)[0].strip()

    # Prompt-injection guard on ALL untrusted web text
    safe_title, f1 = sanitize_rag_chunk_text(clean_title)
    safe_desc, f2 = sanitize_rag_chunk_text(clean_desc)
    safe_body, f3 = sanitize_rag_chunk_text(clean_body)

    return ExtractedPage(
        url=url,
        canonical_url=canon_url,
        title=safe_title,
        description=safe_desc,
        text=safe_body,
        published_at=published_at,
        injection_sanitized=(f1 or f2 or f3 or parser.saw_control_tag),
        extractor=extractor_used,
    )


async def fetch_and_extract_page(
    url: str,
    *,
    timeout: float = 10.0,
    max_bytes: int = 1_048_576,
    max_redirects: int = 5,
    max_chars: int = 4000,
    allow_private_ips: bool = False,
    resolve_dns: bool = True,
    client: httpx.AsyncClient | None = None,
) -> ExtractedPage:
    """Safely fetch a web page with per-hop SSRF validation & streaming size cap."""
    current_url = validate_ssrf_url(
        url, allow_private_ips=allow_private_ips, resolve_dns=resolve_dns
    )

    owns_client = client is None
    http_client = client or httpx.AsyncClient(
        headers={"User-Agent": DEFAULT_USER_AGENT, "Accept-Language": "fa,en;q=0.8"},
        follow_redirects=False,
        timeout=timeout,
    )
    try:
        for _hop in range(max_redirects + 1):
            async with http_client.stream("GET", current_url, timeout=timeout) as resp:
                # Re-validate SSRF on EVERY redirect hop!
                if resp.status_code in {301, 302, 303, 307, 308}:
                    location = resp.headers.get("location", "").strip()
                    if not location:
                        raise ValueError(f"Redirect {resp.status_code} missing Location header.")
                    next_url = urljoin(current_url, location)
                    current_url = validate_ssrf_url(
                        next_url,
                        allow_private_ips=allow_private_ips,
                        resolve_dns=resolve_dns,
                    )
                    continue

                resp.raise_for_status()
                ctype = resp.headers.get("content-type", "text/html").split(";")[0].strip().lower()
                if not any(ctype == allowed for allowed in _ALLOWED_CONTENT_TYPES):
                    raise ValueError(f"Unsupported content-type: {ctype!r}")

                buf = bytearray()
                async for chunk in resp.aiter_bytes(chunk_size=16384):
                    remaining = max_bytes - len(buf)
                    if remaining <= 0:
                        break
                    buf.extend(chunk[:remaining])
                    if len(buf) >= max_bytes:
                        break

                encoding = resp.encoding or "utf-8"
                raw_text = bytes(buf).decode(encoding, errors="replace")

                if ctype == "text/plain":
                    norm = normalize_persian_text(raw_text)[:max_chars]
                    safe_txt, flagged = sanitize_rag_chunk_text(norm)
                    return ExtractedPage(
                        url=current_url,
                        canonical_url=canonicalize_url(current_url),
                        title="",
                        description="",
                        text=safe_txt,
                        published_at=None,
                        injection_sanitized=flagged,
                        extractor="plain",
                    )
                return extract_article_from_html(raw_text, url=current_url, max_chars=max_chars)

        raise SSRFBlockedError(f"Exceeded maximum redirects ({max_redirects}) for {url!r}")
    finally:
        if owns_client:
            await http_client.aclose()
