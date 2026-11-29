"""Pluggable Search Engine Adapters for AAIP Phase 4 Multi-Engine Meta-Search.

Covers all 6 official AAIP `web_search` engines (`ALLOWED_WEB_ENGINES`):
1. `wikipedia`  — Zero-key MediaWiki Action API (`fa.wikipedia.org` for Persian, `en.wikipedia.org` for English).
2. `duckduckgo` — Zero-key via `ddgs` / `duckduckgo_search` (fresh instance per call in `asyncio.to_thread`)
                  with an automatic zero-dependency HTML-lite fallback (`html.duckduckgo.com/html/`).
3. `searxng`    — Configurable private/public SearXNG JSON API (`SEARXNG_URL`).
4. `brave`      — Official Brave Web Search API (`BRAVE_API_KEY`).
5. `google`     — Official Google Custom Search JSON API (`GOOGLE_API_KEY` + `GOOGLE_CSE_ID`).
6. `bing`       — Official Bing Web Search API (`BING_API_KEY`).

Every adapter treats HTTP 202 / 429 rate-limits, timeouts, and missing credentials cleanly
via `EngineSearchError(code=...)` so one failing engine NEVER breaks the other engines.
"""

from __future__ import annotations

import asyncio
import os
import re
from dataclasses import dataclass
from html import unescape
from typing import Any, Protocol
from urllib.parse import parse_qs, quote, unquote, urlsplit

import httpx

from aaip.data.persian_cleaner import normalize_persian_text
from aaip.web.extractor import DEFAULT_USER_AGENT

_PERSIAN_CHAR_RE = re.compile(r"[\u0621-\u064a\u067e\u0686\u0698\u06a9\u06af\u06cc]")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")

# DuckDuckGo HTML-lite result extractors (fallback when `ddgs` is not installed)
_DDG_LINK_RE = re.compile(
    r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
    re.IGNORECASE | re.DOTALL,
)
_DDG_SNIPPET_RE = re.compile(
    r'<(?:a|div)[^>]+class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div)>',
    re.IGNORECASE | re.DOTALL,
)


class EngineSearchError(RuntimeError):
    """Structured per-engine failure so Meta-Search reports exact status cleanly."""

    def __init__(self, engine: str, code: str, message: str) -> None:
        super().__init__(f"[{engine}:{code}] {message}")
        self.engine = engine
        self.code = code  # "unconfigured" | "rate_limited" | "timeout" | "http_error" | "error"


@dataclass
class RawSearchHit:
    """Normalized raw result returned by a single search engine adapter."""

    engine: str
    title: str
    url: str
    snippet: str
    rank: int
    published_at: str | None = None


class SearchEngineAdapter(Protocol):
    """Protocol implemented by all search engine plugins."""

    @property
    def name(self) -> str: ...

    def is_configured(self) -> bool: ...

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        recency_days: int | None = None,
        timeout: float = 8.0,
        client: httpx.AsyncClient | None = None,
    ) -> list[RawSearchHit]: ...


def _clean_html_snippet(raw: str) -> str:
    stripped = _HTML_TAG_RE.sub("", raw or "")
    return normalize_persian_text(unescape(stripped)).strip()


def _extract_iso_date(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    m = _ISO_DATE_RE.search(val)
    return m.group(1) if m else None


def _recency_to_searxng_range(recency_days: int | None) -> str | None:
    if recency_days is None:
        return None
    if recency_days <= 1:
        return "day"
    if recency_days <= 7:
        return "week"
    if recency_days <= 31:
        return "month"
    return "year"


def _recency_to_ddg_timelimit(recency_days: int | None) -> str | None:
    if recency_days is None:
        return None
    if recency_days <= 1:
        return "d"
    if recency_days <= 7:
        return "w"
    if recency_days <= 31:
        return "m"
    return "y"


def _recency_to_brave_freshness(recency_days: int | None) -> str | None:
    if recency_days is None:
        return None
    if recency_days <= 1:
        return "pd"
    if recency_days <= 7:
        return "pw"
    if recency_days <= 31:
        return "pm"
    return "py"


def _unwrap_ddg_redirect(href: str) -> str:
    """Extract target URL from DuckDuckGo's `/l/?uddg=...` redirect wrapper."""
    raw = unescape((href or "").strip())
    if raw.startswith("//"):
        raw = "https:" + raw
    parts = urlsplit(raw)
    if "duckduckgo.com" in (parts.hostname or "") and parts.path.startswith("/l/"):
        qs = parse_qs(parts.query)
        uddg = qs.get("uddg")
        if uddg and uddg[0]:
            return unquote(uddg[0])
    return raw


class WikipediaAdapter:
    """Zero-key Wikipedia MediaWiki Action API adapter (auto-selects `fa` vs `en`)."""

    @property
    def name(self) -> str:
        return "wikipedia"

    def is_configured(self) -> bool:
        return True

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        recency_days: int | None = None,
        timeout: float = 8.0,
        client: httpx.AsyncClient | None = None,
    ) -> list[RawSearchHit]:
        del recency_days  # MediaWiki search does not filter by publication date
        has_persian = bool(_PERSIAN_CHAR_RE.search(query))
        lang = "fa" if has_persian else "en"
        endpoint = f"https://{lang}.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": str(max(1, min(max_results, 15))),
            "format": "json",
            "utf8": "1",
        }
        owns = client is None
        http = client or httpx.AsyncClient(headers={"User-Agent": DEFAULT_USER_AGENT})
        try:
            resp = await http.get(endpoint, params=params, timeout=timeout)
            if resp.status_code in {202, 429}:
                raise EngineSearchError(self.name, "rate_limited", f"HTTP {resp.status_code}")
            if resp.status_code != 200:
                raise EngineSearchError(self.name, "http_error", f"HTTP {resp.status_code}")
            data = resp.json()
            items = data.get("query", {}).get("search", [])
            hits: list[RawSearchHit] = []
            for rank, item in enumerate(items[:max_results], start=1):
                title = normalize_persian_text(str(item.get("title", "")))
                if not title:
                    continue
                slug = quote(title.replace(" ", "_"), safe="()_-,.")
                url = f"https://{lang}.wikipedia.org/wiki/{slug}"
                snippet = _clean_html_snippet(str(item.get("snippet", "")))
                published = _extract_iso_date(item.get("timestamp"))
                hits.append(
                    RawSearchHit(
                        engine=self.name,
                        title=title,
                        url=url,
                        snippet=snippet,
                        rank=rank,
                        published_at=published,
                    )
                )
            return hits
        except EngineSearchError:
            raise
        except httpx.TimeoutException as exc:
            raise EngineSearchError(self.name, "timeout", str(exc)) from exc
        except Exception as exc:
            raise EngineSearchError(self.name, "error", str(exc)) from exc
        finally:
            if owns:
                await http.aclose()


class DuckDuckGoAdapter:
    """Zero-key DuckDuckGo adapter (`ddgs` / `duckduckgo_search` + HTML-lite fallback)."""

    @property
    def name(self) -> str:
        return "duckduckgo"

    def is_configured(self) -> bool:
        return True

    @staticmethod
    def _run_ddgs_sync(query: str, max_results: int, timelimit: str | None) -> list[RawSearchHit] | None:
        ddgs_cls = None
        try:
            from ddgs import DDGS  # type: ignore[import-not-found]

            ddgs_cls = DDGS
        except ImportError:
            try:
                from duckduckgo_search import DDGS  # type: ignore[import-not-found]

                ddgs_cls = DDGS
            except ImportError:
                return None

        # Always create a fresh DDGS instance per call (thread-safety requirement!)
        ddgs = ddgs_cls()
        kwargs: dict[str, Any] = {"max_results": max_results}
        if timelimit:
            kwargs["timelimit"] = timelimit
        rows = list(ddgs.text(query, **kwargs) or [])
        hits: list[RawSearchHit] = []
        for rank, row in enumerate(rows[:max_results], start=1):
            href = str(row.get("href") or row.get("url") or "").strip()
            if not href:
                continue
            hits.append(
                RawSearchHit(
                    engine="duckduckgo",
                    title=normalize_persian_text(str(row.get("title", ""))),
                    url=href,
                    snippet=normalize_persian_text(str(row.get("body") or row.get("snippet") or "")),
                    rank=rank,
                )
            )
        return hits

    @staticmethod
    def parse_html_lite(html: str, max_results: int) -> list[RawSearchHit]:
        links = _DDG_LINK_RE.findall(html or "")
        snippets = _DDG_SNIPPET_RE.findall(html or "")
        hits: list[RawSearchHit] = []
        for idx, (raw_href, raw_title) in enumerate(links[:max_results]):
            url = _unwrap_ddg_redirect(raw_href)
            if not url.startswith(("http://", "https://")):
                continue
            title = _clean_html_snippet(raw_title)
            snip = _clean_html_snippet(snippets[idx]) if idx < len(snippets) else ""
            hits.append(
                RawSearchHit(
                    engine="duckduckgo",
                    title=title,
                    url=url,
                    snippet=snip,
                    rank=len(hits) + 1,
                )
            )
        return hits

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        recency_days: int | None = None,
        timeout: float = 8.0,
        client: httpx.AsyncClient | None = None,
    ) -> list[RawSearchHit]:
        timelimit = _recency_to_ddg_timelimit(recency_days)

        # 1. Try installed `ddgs` / `duckduckgo_search` safely inside a worker thread
        try:
            ddgs_hits = await asyncio.wait_for(
                asyncio.to_thread(self._run_ddgs_sync, query, max_results, timelimit),
                timeout=timeout,
            )
            if ddgs_hits is not None:
                return ddgs_hits
        except asyncio.TimeoutError as exc:
            raise EngineSearchError(self.name, "timeout", "ddgs timed out") from exc
        except Exception as exc:
            # Fall through to HTML-lite only if package missing; rate-limit errors surface cleanly
            if "202" in str(exc) or "ratelimit" in str(exc).lower():
                raise EngineSearchError(self.name, "rate_limited", str(exc)) from exc

        # 2. Zero-dependency HTML-lite fallback (`html.duckduckgo.com/html/`)
        params: dict[str, str] = {"q": query}
        if timelimit:
            params["df"] = timelimit
        owns = client is None
        http = client or httpx.AsyncClient(headers={"User-Agent": DEFAULT_USER_AGENT})
        try:
            resp = await http.post(
                "https://html.duckduckgo.com/html/",
                data=params,
                timeout=timeout,
            )
            if resp.status_code in {202, 403, 429}:
                raise EngineSearchError(self.name, "rate_limited", f"HTTP {resp.status_code}")
            if resp.status_code != 200:
                raise EngineSearchError(self.name, "http_error", f"HTTP {resp.status_code}")
            return self.parse_html_lite(resp.text, max_results=max_results)
        except EngineSearchError:
            raise
        except httpx.TimeoutException as exc:
            raise EngineSearchError(self.name, "timeout", str(exc)) from exc
        except Exception as exc:
            raise EngineSearchError(self.name, "error", str(exc)) from exc
        finally:
            if owns:
                await http.aclose()


class SearXNGAdapter:
    """Privacy-respecting SearXNG JSON API adapter (`SEARXNG_URL`)."""

    def __init__(self, base_url: str | None = None) -> None:
        self._base_url = (base_url if base_url is not None else os.environ.get("SEARXNG_URL", "")).strip().rstrip("/")

    @property
    def name(self) -> str:
        return "searxng"

    def is_configured(self) -> bool:
        return bool(self._base_url)

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        recency_days: int | None = None,
        timeout: float = 8.0,
        client: httpx.AsyncClient | None = None,
    ) -> list[RawSearchHit]:
        if not self.is_configured():
            raise EngineSearchError(self.name, "unconfigured", "SEARXNG_URL is not set.")

        params: dict[str, str] = {"q": query, "format": "json"}
        tr = _recency_to_searxng_range(recency_days)
        if tr:
            params["time_range"] = tr

        owns = client is None
        http = client or httpx.AsyncClient(headers={"User-Agent": DEFAULT_USER_AGENT})
        try:
            resp = await http.get(f"{self._base_url}/search", params=params, timeout=timeout)
            if resp.status_code in {202, 429}:
                raise EngineSearchError(self.name, "rate_limited", f"HTTP {resp.status_code}")
            if resp.status_code != 200:
                raise EngineSearchError(self.name, "http_error", f"HTTP {resp.status_code}")
            data = resp.json()
            hits: list[RawSearchHit] = []
            for rank, row in enumerate(data.get("results", [])[:max_results], start=1):
                url = str(row.get("url", "")).strip()
                if not url:
                    continue
                hits.append(
                    RawSearchHit(
                        engine=self.name,
                        title=normalize_persian_text(str(row.get("title", ""))),
                        url=url,
                        snippet=normalize_persian_text(str(row.get("content", ""))),
                        rank=rank,
                        published_at=_extract_iso_date(row.get("publishedDate")),
                    )
                )
            return hits
        except EngineSearchError:
            raise
        except httpx.TimeoutException as exc:
            raise EngineSearchError(self.name, "timeout", str(exc)) from exc
        except Exception as exc:
            raise EngineSearchError(self.name, "error", str(exc)) from exc
        finally:
            if owns:
                await http.aclose()


class BraveSearchAdapter:
    """Official Brave Web Search API adapter (`BRAVE_API_KEY`)."""

    def __init__(self, api_key: str | None = None) -> None:
        self._api_key = (api_key if api_key is not None else os.environ.get("BRAVE_API_KEY", "")).strip()

    @property
    def name(self) -> str:
        return "brave"

    def is_configured(self) -> bool:
        return bool(self._api_key)

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        recency_days: int | None = None,
        timeout: float = 8.0,
        client: httpx.AsyncClient | None = None,
    ) -> list[RawSearchHit]:
        if not self.is_configured():
            raise EngineSearchError(self.name, "unconfigured", "BRAVE_API_KEY is not set.")

        params: dict[str, Any] = {"q": query, "count": max(1, min(max_results, 15))}
        fresh = _recency_to_brave_freshness(recency_days)
        if fresh:
            params["freshness"] = fresh

        headers = {
            "Accept": "application/json",
            "X-Subscription-Token": self._api_key,
            "User-Agent": DEFAULT_USER_AGENT,
        }
        owns = client is None
        http = client or httpx.AsyncClient()
        try:
            resp = await http.get(
                "https://api.search.brave.com/res/v1/web/search",
                params=params,
                headers=headers,
                timeout=timeout,
            )
            if resp.status_code in {202, 429}:
                raise EngineSearchError(self.name, "rate_limited", f"HTTP {resp.status_code}")
            if resp.status_code != 200:
                raise EngineSearchError(self.name, "http_error", f"HTTP {resp.status_code}")
            rows = resp.json().get("web", {}).get("results", [])
            hits: list[RawSearchHit] = []
            for rank, row in enumerate(rows[:max_results], start=1):
                url = str(row.get("url", "")).strip()
                if not url:
                    continue
                hits.append(
                    RawSearchHit(
                        engine=self.name,
                        title=normalize_persian_text(str(row.get("title", ""))),
                        url=url,
                        snippet=normalize_persian_text(str(row.get("description", ""))),
                        rank=rank,
                        published_at=_extract_iso_date(row.get("page_age")),
                    )
                )
            return hits
        except EngineSearchError:
            raise
        except httpx.TimeoutException as exc:
            raise EngineSearchError(self.name, "timeout", str(exc)) from exc
        except Exception as exc:
            raise EngineSearchError(self.name, "error", str(exc)) from exc
        finally:
            if owns:
                await http.aclose()


class GoogleCSEAdapter:
    """Official Google Custom Search JSON API adapter (`GOOGLE_API_KEY` + `GOOGLE_CSE_ID`)."""

    def __init__(self, api_key: str | None = None, cse_id: str | None = None) -> None:
        self._api_key = (api_key if api_key is not None else os.environ.get("GOOGLE_API_KEY", "")).strip()
        self._cse_id = (cse_id if cse_id is not None else os.environ.get("GOOGLE_CSE_ID", "")).strip()

    @property
    def name(self) -> str:
        return "google"

    def is_configured(self) -> bool:
        return bool(self._api_key and self._cse_id)

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        recency_days: int | None = None,
        timeout: float = 8.0,
        client: httpx.AsyncClient | None = None,
    ) -> list[RawSearchHit]:
        if not self.is_configured():
            raise EngineSearchError(self.name, "unconfigured", "GOOGLE_API_KEY / GOOGLE_CSE_ID not set.")

        params: dict[str, Any] = {
            "key": self._api_key,
            "cx": self._cse_id,
            "q": query,
            "num": max(1, min(max_results, 10)),
        }
        if recency_days is not None:
            params["dateRestrict"] = f"d{max(1, int(recency_days))}"

        owns = client is None
        http = client or httpx.AsyncClient(headers={"User-Agent": DEFAULT_USER_AGENT})
        try:
            resp = await http.get(
                "https://www.googleapis.com/customsearch/v1",
                params=params,
                timeout=timeout,
            )
            if resp.status_code in {202, 429}:
                raise EngineSearchError(self.name, "rate_limited", f"HTTP {resp.status_code}")
            if resp.status_code != 200:
                raise EngineSearchError(self.name, "http_error", f"HTTP {resp.status_code}")
            items = resp.json().get("items", [])
            hits: list[RawSearchHit] = []
            for rank, row in enumerate(items[:max_results], start=1):
                url = str(row.get("link", "")).strip()
                if not url:
                    continue
                hits.append(
                    RawSearchHit(
                        engine=self.name,
                        title=normalize_persian_text(str(row.get("title", ""))),
                        url=url,
                        snippet=normalize_persian_text(str(row.get("snippet", ""))),
                        rank=rank,
                    )
                )
            return hits
        except EngineSearchError:
            raise
        except httpx.TimeoutException as exc:
            raise EngineSearchError(self.name, "timeout", str(exc)) from exc
        except Exception as exc:
            raise EngineSearchError(self.name, "error", str(exc)) from exc
        finally:
            if owns:
                await http.aclose()


class BingSearchAdapter:
    """Official Bing Web Search API v7 adapter (`BING_API_KEY`)."""

    def __init__(self, api_key: str | None = None) -> None:
        self._api_key = (api_key if api_key is not None else os.environ.get("BING_API_KEY", "")).strip()

    @property
    def name(self) -> str:
        return "bing"

    def is_configured(self) -> bool:
        return bool(self._api_key)

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        recency_days: int | None = None,
        timeout: float = 8.0,
        client: httpx.AsyncClient | None = None,
    ) -> list[RawSearchHit]:
        if not self.is_configured():
            raise EngineSearchError(self.name, "unconfigured", "BING_API_KEY is not set.")

        params: dict[str, Any] = {"q": query, "count": max(1, min(max_results, 15))}
        if recency_days is not None:
            if recency_days <= 1:
                params["freshness"] = "Day"
            elif recency_days <= 7:
                params["freshness"] = "Week"
            elif recency_days <= 31:
                params["freshness"] = "Month"

        headers = {
            "Ocp-Apim-Subscription-Key": self._api_key,
            "User-Agent": DEFAULT_USER_AGENT,
        }
        owns = client is None
        http = client or httpx.AsyncClient()
        try:
            resp = await http.get(
                "https://api.bing.microsoft.com/v7.0/search",
                params=params,
                headers=headers,
                timeout=timeout,
            )
            if resp.status_code in {202, 429}:
                raise EngineSearchError(self.name, "rate_limited", f"HTTP {resp.status_code}")
            if resp.status_code != 200:
                raise EngineSearchError(self.name, "http_error", f"HTTP {resp.status_code}")
            rows = resp.json().get("webPages", {}).get("value", [])
            hits: list[RawSearchHit] = []
            for rank, row in enumerate(rows[:max_results], start=1):
                url = str(row.get("url", "")).strip()
                if not url:
                    continue
                hits.append(
                    RawSearchHit(
                        engine=self.name,
                        title=normalize_persian_text(str(row.get("name", ""))),
                        url=url,
                        snippet=normalize_persian_text(str(row.get("snippet", ""))),
                        rank=rank,
                        published_at=_extract_iso_date(row.get("dateLastCrawled")),
                    )
                )
            return hits
        except EngineSearchError:
            raise
        except httpx.TimeoutException as exc:
            raise EngineSearchError(self.name, "timeout", str(exc)) from exc
        except Exception as exc:
            raise EngineSearchError(self.name, "error", str(exc)) from exc
        finally:
            if owns:
                await http.aclose()


def build_default_adapters() -> dict[str, SearchEngineAdapter]:
    """Instantiate all 6 official AAIP engine adapters."""
    adapters: list[SearchEngineAdapter] = [
        SearXNGAdapter(),
        BraveSearchAdapter(),
        GoogleCSEAdapter(),
        BingSearchAdapter(),
        DuckDuckGoAdapter(),
        WikipediaAdapter(),
    ]
    return {a.name: a for a in adapters}
