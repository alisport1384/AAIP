"""Async Multi-Engine Meta-Search Orchestrator for AAIP Phase 4.

Capabilities:
1. Parallel `asyncio.gather(..., return_exceptions=True)` fan-out with independent per-engine
   `asyncio.wait_for` timeout so one stalled/rate-limited engine NEVER blocks the rest.
2. Automatic fallback to configured zero-key engines (`duckduckgo`, `wikipedia`) when
   explicitly requested paid/private engines are unconfigured or rate-limited.
3. Cross-engine Canonical URL Deduplication (`dedup_url_key`) merging results found by
   multiple engines into one consensus record.
4. Transparent ranking via Reciprocal Rank Fusion (`k=60`) + multi-engine consensus bonus
   + domain credibility weighting (`score_domain_credibility`).
5. Optional SSRF-safe page content enrichment (`enrich_top_k`) and Phase-3 ChatML/`<tool_call>`
   prompt-injection sanitization on every title, snippet, and extracted page body.
6. Emits the exact Phase-2 `web_search` tool response JSON contract (`[WEB-1]`, `[WEB-2]`, ...).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

import httpx

from aaip.rag.engine import sanitize_rag_chunk_text
from aaip.tools.schemas import ALLOWED_WEB_ENGINES
from aaip.web.adapters import (
    EngineSearchError,
    RawSearchHit,
    SearchEngineAdapter,
    build_default_adapters,
)
from aaip.web.extractor import DEFAULT_USER_AGENT, fetch_and_extract_page
from aaip.web.url_utils import (
    canonicalize_url,
    dedup_url_key,
    extract_domain,
    score_domain_credibility,
)


@dataclass
class MetaSearchConfig:
    """Runtime hyperparameters for AAIP Multi-Engine Meta-Search."""

    default_engines: tuple[str, ...] = ("searxng", "brave", "google", "bing", "duckduckgo", "wikipedia")
    per_engine_timeout: float = 8.0
    rrf_k: int = 60
    credibility_weight: float = 0.25
    consensus_bonus_per_engine: float = 0.08
    enable_fallback_on_empty: bool = True
    enable_injection_guard: bool = True
    enrich_top_k: int = 0  # Set > 0 to fetch & extract full article bodies for top K hits
    enrich_timeout: float = 6.0


@dataclass
class WebSearchHit:
    """One deduplicated, ranked, sanitized web evidence item (`WEB-1`, `WEB-2`, ...)."""

    citation_id: str
    engine: str
    engines: list[str]
    title: str
    url: str
    canonical_url: str
    domain: str
    credibility: float
    score: float
    snippet: str
    published_at: str | None = None
    extracted_text: str | None = None
    injection_sanitized: bool = False

    def to_tool_result(self) -> dict[str, Any]:
        item: dict[str, Any] = {
            "id": self.citation_id,
            "engine": self.engine,
            "engines": self.engines,
            "title": self.title,
            "url": self.url,
            "canonical_url": self.canonical_url,
            "domain": self.domain,
            "credibility": round(self.credibility, 4),
            "score": round(self.score, 4),
            "snippet": self.snippet,
        }
        if self.published_at:
            item["published_at"] = self.published_at
        if self.extracted_text:
            item["extracted_text"] = self.extracted_text
        return item


@dataclass
class MetaSearchResult:
    """Complete output of an AAIP Multi-Engine Web Meta-Search run."""

    query: str
    engines_queried: list[str]
    engine_status: dict[str, str]
    results: list[WebSearchHit]
    sufficient_evidence: bool

    def to_tool_payload(self) -> dict[str, Any]:
        """Serialize into the exact Phase-2 `web_search` tool JSON contract."""
        return {
            "status": "ok" if self.results else "no_results",
            "query": self.query,
            "engines_queried": self.engines_queried,
            "engine_status": self.engine_status,
            "sufficient_evidence": self.sufficient_evidence,
            "results": [r.to_tool_result() for r in self.results],
        }


class MultiEngineMetaSearch:
    """Async parallel multi-engine meta-search coordinator."""

    def __init__(
        self,
        *,
        adapters: dict[str, SearchEngineAdapter] | None = None,
        config: MetaSearchConfig | None = None,
    ) -> None:
        self.cfg = config or MetaSearchConfig()
        self.adapters: dict[str, SearchEngineAdapter] = (
            dict(adapters) if adapters is not None else build_default_adapters()
        )

    def _select_engines(self, requested: list[str] | None) -> tuple[list[str], dict[str, str]]:
        """Choose active configured engines while transparently reporting unconfigured ones."""
        status: dict[str, str] = {}
        active: list[str] = []

        if requested:
            candidates = [e.strip().lower() for e in requested if isinstance(e, str) and e.strip()]
        else:
            candidates = list(self.cfg.default_engines)

        seen: set[str] = set()
        for eng in candidates:
            if eng in seen:
                continue
            seen.add(eng)
            adapter = self.adapters.get(eng)
            if adapter is None:
                status[eng] = "unsupported" if eng not in ALLOWED_WEB_ENGINES else "unavailable"
                continue
            if not adapter.is_configured():
                status[eng] = "unconfigured"
                continue
            active.append(eng)

        # If caller requested engines that are ALL unconfigured (e.g. google/brave without keys),
        # automatically fall back to configured zero-key engines so AAIP stays useful online!
        if not active and self.cfg.enable_fallback_on_empty:
            for fallback_name in self.cfg.default_engines:
                adapter = self.adapters.get(fallback_name)
                if adapter is not None and adapter.is_configured() and fallback_name not in active:
                    active.append(fallback_name)

        return active, status

    async def _run_one_engine(
        self,
        adapter: SearchEngineAdapter,
        query: str,
        *,
        max_results: int,
        recency_days: int | None,
        client: httpx.AsyncClient,
    ) -> tuple[str, str, list[RawSearchHit]]:
        try:
            hits = await asyncio.wait_for(
                adapter.search(
                    query,
                    max_results=max_results,
                    recency_days=recency_days,
                    timeout=self.cfg.per_engine_timeout,
                    client=client,
                ),
                timeout=self.cfg.per_engine_timeout + 0.5,
            )
            if not hits:
                return adapter.name, "empty", []
            return adapter.name, "ok", hits
        except asyncio.TimeoutError:
            return adapter.name, "timeout", []
        except EngineSearchError as exc:
            return adapter.name, exc.code, []
        except Exception:
            return adapter.name, "error", []

    def _merge_and_rank(
        self,
        per_engine_hits: dict[str, list[RawSearchHit]],
        *,
        max_results: int,
    ) -> list[WebSearchHit]:
        """Deduplicate by canonical URL key and rank via RRF + consensus + domain credibility."""
        merged: dict[str, dict[str, Any]] = {}
        k = self.cfg.rrf_k

        for eng_name, hits in per_engine_hits.items():
            seen_in_engine: set[str] = set()
            rank = 0
            for raw in hits:
                canon = canonicalize_url(raw.url)
                dkey = dedup_url_key(canon)
                if not dkey or not canon.startswith(("http://", "https://")):
                    continue
                if dkey in seen_in_engine:
                    continue
                seen_in_engine.add(dkey)
                rank += 1
                rrf_contrib = 1.0 / (k + rank)

                if dkey not in merged:
                    merged[dkey] = {
                        "primary_engine": eng_name,
                        "engines": [eng_name],
                        "title": raw.title.strip(),
                        "url": canon,
                        "canonical_url": canon,
                        "domain": extract_domain(canon),
                        "credibility": score_domain_credibility(canon),
                        "snippet": raw.snippet.strip(),
                        "published_at": raw.published_at,
                        "rrf_sum": rrf_contrib,
                    }
                else:
                    rec = merged[dkey]
                    if eng_name not in rec["engines"]:
                        rec["engines"].append(eng_name)
                    rec["rrf_sum"] += rrf_contrib
                    # Prefer HTTPS over HTTP when deduplicating identical pages
                    if rec["url"].startswith("http://") and canon.startswith("https://"):
                        rec["url"] = canon
                        rec["canonical_url"] = canon
                    # Keep the richer title/snippet & earliest non-empty published_at
                    if len(raw.title.strip()) > len(rec["title"]):
                        rec["title"] = raw.title.strip()
                    if len(raw.snippet.strip()) > len(rec["snippet"]):
                        rec["snippet"] = raw.snippet.strip()
                    if not rec["published_at"] and raw.published_at:
                        rec["published_at"] = raw.published_at

        if not merged:
            return []

        max_rrf = max(rec["rrf_sum"] for rec in merged.values()) or 1.0
        scored_records: list[tuple[float, dict[str, Any]]] = []
        for rec in merged.values():
            norm_rrf = rec["rrf_sum"] / max_rrf
            consensus_bonus = self.cfg.consensus_bonus_per_engine * max(0, len(rec["engines"]) - 1)
            cred = rec["credibility"]
            final_score = min(
                1.0,
                round(
                    (1.0 - self.cfg.credibility_weight) * norm_rrf
                    + self.cfg.credibility_weight * cred
                    + consensus_bonus,
                    4,
                ),
            )
            scored_records.append((final_score, rec))

        scored_records.sort(key=lambda pair: (-pair[0], -len(pair[1]["engines"]), pair[1]["canonical_url"]))

        results: list[WebSearchHit] = []
        for idx, (score, rec) in enumerate(scored_records[:max_results], start=1):
            if self.cfg.enable_injection_guard:
                safe_title, f1 = sanitize_rag_chunk_text(rec["title"])
                safe_snip, f2 = sanitize_rag_chunk_text(rec["snippet"])
                sanitized = f1 or f2
            else:
                safe_title, safe_snip, sanitized = rec["title"], rec["snippet"], False

            results.append(
                WebSearchHit(
                    citation_id=f"WEB-{idx}",
                    engine=rec["primary_engine"],
                    engines=rec["engines"],
                    title=safe_title,
                    url=rec["url"],
                    canonical_url=rec["canonical_url"],
                    domain=rec["domain"],
                    credibility=rec["credibility"],
                    score=score,
                    snippet=safe_snip,
                    published_at=rec["published_at"],
                    injection_sanitized=sanitized,
                )
            )
        return results

    async def search(
        self,
        query: str,
        *,
        engines: list[str] | None = None,
        recency_days: int | None = None,
        max_results: int = 5,
        enrich_top_k: int | None = None,
    ) -> MetaSearchResult:
        """Execute parallel multi-engine search with timeout isolation, dedup & ranking."""
        clean_query = (query or "").strip()
        bounded_max = max(1, min(int(max_results), 15))
        if not clean_query:
            return MetaSearchResult(
                query="",
                engines_queried=[],
                engine_status={},
                results=[],
                sufficient_evidence=False,
            )

        active_engines, engine_status = self._select_engines(engines)
        if not active_engines:
            return MetaSearchResult(
                query=clean_query,
                engines_queried=[],
                engine_status=engine_status,
                results=[],
                sufficient_evidence=False,
            )

        per_engine_hits: dict[str, list[RawSearchHit]] = {}
        async with httpx.AsyncClient(
            headers={"User-Agent": DEFAULT_USER_AGENT, "Accept-Language": "fa,en;q=0.8"}
        ) as client:
            tasks = [
                self._run_one_engine(
                    self.adapters[eng],
                    clean_query,
                    max_results=bounded_max,
                    recency_days=recency_days,
                    client=client,
                )
                for eng in active_engines
            ]
            outcomes = await asyncio.gather(*tasks, return_exceptions=True)

            for outcome in outcomes:
                if isinstance(outcome, BaseException):
                    continue
                eng_name, status_code, hits = outcome
                engine_status[eng_name] = status_code
                if hits:
                    per_engine_hits[eng_name] = hits

            # Fallback pass: if caller asked for specific engines and ALL failed/rate-limited,
            # try remaining configured free engines automatically.
            if not per_engine_hits and engines and self.cfg.enable_fallback_on_empty:
                fallback_engines = [
                    name
                    for name in self.cfg.default_engines
                    if name not in active_engines
                    and name in self.adapters
                    and self.adapters[name].is_configured()
                ]
                if fallback_engines:
                    fb_tasks = [
                        self._run_one_engine(
                            self.adapters[eng],
                            clean_query,
                            max_results=bounded_max,
                            recency_days=recency_days,
                            client=client,
                        )
                        for eng in fallback_engines
                    ]
                    for outcome in await asyncio.gather(*fb_tasks, return_exceptions=True):
                        if isinstance(outcome, BaseException):
                            continue
                        eng_name, status_code, hits = outcome
                        active_engines.append(eng_name)
                        engine_status[eng_name] = status_code
                        if hits:
                            per_engine_hits[eng_name] = hits

            ranked_hits = self._merge_and_rank(per_engine_hits, max_results=bounded_max)

            # Optional SSRF-protected live article extraction for top-K results
            k_enrich = self.cfg.enrich_top_k if enrich_top_k is None else max(0, int(enrich_top_k))
            if k_enrich > 0 and ranked_hits:
                enrich_targets = ranked_hits[:k_enrich]
                pages = await asyncio.gather(
                    *(
                        fetch_and_extract_page(
                            h.url,
                            timeout=self.cfg.enrich_timeout,
                            max_chars=1500,
                            client=client,
                        )
                        for h in enrich_targets
                    ),
                    return_exceptions=True,
                )
                for hit, page in zip(enrich_targets, pages):
                    if isinstance(page, BaseException):
                        continue
                    if page.text:
                        hit.extracted_text = page.text
                    if not hit.published_at and page.published_at:
                        hit.published_at = page.published_at
                    if page.injection_sanitized:
                        hit.injection_sanitized = True

        return MetaSearchResult(
            query=clean_query,
            engines_queried=active_engines,
            engine_status=engine_status,
            results=ranked_hits,
            sufficient_evidence=len(ranked_hits) > 0,
        )

    async def as_tool_response(
        self,
        query: str,
        *,
        engines: list[str] | None = None,
        recency_days: int | None = None,
        max_results: int = 5,
    ) -> dict[str, Any]:
        """Execute `web_search` returning the exact Phase-2 tool JSON payload."""
        res = await self.search(
            query,
            engines=engines,
            recency_days=recency_days,
            max_results=max_results,
        )
        return res.to_tool_payload()

    def search_sync(
        self,
        query: str,
        *,
        engines: list[str] | None = None,
        recency_days: int | None = None,
        max_results: int = 5,
    ) -> MetaSearchResult:
        """Synchronous convenience wrapper for CLI / non-async callers."""
        return asyncio.run(
            self.search(
                query,
                engines=engines,
                recency_days=recency_days,
                max_results=max_results,
            )
        )
