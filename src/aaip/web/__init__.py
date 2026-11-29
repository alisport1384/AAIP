"""AAIP Phase 4: Multi-Engine Web Meta-Search, SSRF-Safe Fetcher & Clean Persian Extractor."""

from aaip.web.adapters import (
    BingSearchAdapter,
    BraveSearchAdapter,
    DuckDuckGoAdapter,
    EngineSearchError,
    GoogleCSEAdapter,
    RawSearchHit,
    SearchEngineAdapter,
    SearXNGAdapter,
    WikipediaAdapter,
    build_default_adapters,
)
from aaip.web.extractor import (
    ExtractedPage,
    extract_article_from_html,
    fetch_and_extract_page,
)
from aaip.web.meta_search import (
    MetaSearchConfig,
    MetaSearchResult,
    MultiEngineMetaSearch,
    WebSearchHit,
)
from aaip.web.url_utils import (
    SSRFBlockedError,
    canonicalize_url,
    dedup_url_key,
    extract_domain,
    score_domain_credibility,
    validate_ssrf_url,
)

__all__ = [
    "BingSearchAdapter",
    "BraveSearchAdapter",
    "DuckDuckGoAdapter",
    "EngineSearchError",
    "ExtractedPage",
    "GoogleCSEAdapter",
    "MetaSearchConfig",
    "MetaSearchResult",
    "MultiEngineMetaSearch",
    "RawSearchHit",
    "SSRFBlockedError",
    "SearchEngineAdapter",
    "SearXNGAdapter",
    "WebSearchHit",
    "WikipediaAdapter",
    "build_default_adapters",
    "canonicalize_url",
    "dedup_url_key",
    "extract_article_from_html",
    "extract_domain",
    "fetch_and_extract_page",
    "score_domain_credibility",
    "validate_ssrf_url",
]
