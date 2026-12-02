"""Phase 0 Frozen 6+1 JSON Tool Contracts & Physical Write-Isolation Guard.

Enforces the Zero-Drift architectural invariant:
- `READ_ONLY_TOOLS` (6 public tools) are available to Default Chat, Disagreement Mode,
  and both Binary Discovery Mirrors. `kb_commit_discovery` is PHYSICALLY ABSENT here.
- `ARBITER_COMMIT_TOOLS` (1 exclusive write tool: `kb_commit_discovery`) is strictly
  isolated for Binary Discovery Step 6 only.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Final

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_CONTRACTS_PATH: Final[Path] = REPO_ROOT / "configs" / "tool_contracts.json"

READ_ONLY_TOOL_NAMES: Final[frozenset[str]] = frozenset(
    {
        "kb_list_categories",
        "kb_query",
        "web_search",
        "read_webpage",
        "bash",
        "ask_user",
    }
)
ARBITER_COMMIT_TOOL_NAMES: Final[frozenset[str]] = frozenset({"kb_commit_discovery"})

VALID_ENGINE_GROUPS: Final[frozenset[str]] = frozenset(
    {"general_web", "arxiv", "pubmed", "scholar", "code", "news_wiki"}
)
VALID_TIME_RANGES: Final[frozenset[str]] = frozenset({"any", "day", "month", "year"})
VALID_OUTCOME_TYPES: Final[frozenset[str]] = frozenset(
    {"decisive_win", "conditional_synthesis"}
)
VALID_VOLATILITY_CLASSES: Final[frozenset[str]] = frozenset(
    {
        "immutable_logic_or_core_cs",
        "slow_moving_science_or_engineering",
        "fast_moving_tech_or_policy",
        "volatile_news_or_market",
    }
)

_ISO_UTC_RE: Final[re.Pattern[str]] = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2})$"
)
_SLUG_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9]+(?:[_-][a-z0-9]+)*(?:/[a-z0-9]+(?:[_-][a-z0-9]+)*)*$")


def compute_file_sha256(path: str | Path) -> str:
    """Compute canonical lowercase hex SHA-256 digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_tool_contracts(path: str | Path = DEFAULT_CONTRACTS_PATH) -> dict[str, Any]:
    """Load and structurally validate the frozen 6+1 JSON tool contracts."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    ro_names = {t["function"]["name"] for t in raw.get("read_only_tools", [])}
    commit_names = {t["function"]["name"] for t in raw.get("arbiter_commit_tools", [])}

    if ro_names != READ_ONLY_TOOL_NAMES:
        raise ValueError(f"Frozen read_only_tools mismatch: {ro_names} != {READ_ONLY_TOOL_NAMES}")
    if commit_names != ARBITER_COMMIT_TOOL_NAMES:
        raise ValueError(
            f"Frozen arbiter_commit_tools mismatch: {commit_names} != {ARBITER_COMMIT_TOOL_NAMES}"
        )
    if ro_names & commit_names:
        raise ValueError("Security violation: commit tool leaked into read_only_tools!")
    return raw


def get_read_only_tools(*, include_ask_user: bool = True) -> list[dict[str, Any]]:
    """Return a deep copy of the frozen READ_ONLY_TOOLS list (never contains write tools)."""
    contracts = load_tool_contracts()
    tools = copy.deepcopy(contracts["read_only_tools"])
    if not include_ask_user:
        tools = [t for t in tools if t["function"]["name"] != "ask_user"]
    return tools


def get_arbiter_commit_tools() -> list[dict[str, Any]]:
    """Return a deep copy of the exclusive Step-6 ARBITER_COMMIT_TOOLS list."""
    contracts = load_tool_contracts()
    return copy.deepcopy(contracts["arbiter_commit_tools"])


def validate_tool_call_arguments(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    allow_commit: bool = False,
) -> tuple[bool, str, dict[str, Any]]:
    """Strictly validate tool name, permission boundary, and parameter schema.

    Returns:
        (is_valid, error_message, normalized_arguments)
    """
    if not isinstance(arguments, dict):
        return False, "Tool arguments must be a JSON object.", {}

    if tool_name in ARBITER_COMMIT_TOOL_NAMES and not allow_commit:
        return (
            False,
            "Access denied: `kb_commit_discovery` is physically locked outside Binary Discovery Step 6.",
            {},
        )

    allowed_names = (
        READ_ONLY_TOOL_NAMES | ARBITER_COMMIT_TOOL_NAMES
        if allow_commit
        else READ_ONLY_TOOL_NAMES
    )
    if tool_name not in allowed_names:
        return False, f"Unknown or disallowed tool: {tool_name!r}", {}

    if tool_name == "kb_list_categories":
        if arguments:
            return False, "kb_list_categories accepts no arguments.", {}
        return True, "", {}

    if tool_name == "kb_query":
        extra = set(arguments.keys()) - {"category_slug", "query", "top_k"}
        if extra:
            return False, f"Unexpected arguments for kb_query: {sorted(extra)}", {}
        slug = arguments.get("category_slug")
        query = arguments.get("query")
        top_k = arguments.get("top_k", 5)
        if not isinstance(slug, str):
            return False, "kb_query.category_slug must be a string.", {}
        if slug and not _SLUG_RE.match(slug):
            return False, f"Invalid category_slug format: {slug!r}", {}
        if not isinstance(query, str) or not query.strip():
            return False, "kb_query.query must be a non-empty string.", {}
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not (1 <= top_k <= 20):
            return False, "kb_query.top_k must be an integer between 1 and 20.", {}
        return True, "", {"category_slug": slug.strip(), "query": query.strip(), "top_k": top_k}

    if tool_name == "web_search":
        extra = set(arguments.keys()) - {
            "query",
            "engine_group",
            "time_range",
            "domain_filter",
            "exact_phrase",
        }
        if extra:
            return False, f"Unexpected arguments for web_search: {sorted(extra)}", {}
        query = arguments.get("query")
        group = arguments.get("engine_group")
        time_range = arguments.get("time_range", "any")
        domain_filter = arguments.get("domain_filter", "")
        exact_phrase = arguments.get("exact_phrase", "")
        if not isinstance(query, str) or not query.strip():
            return False, "web_search.query must be a non-empty string.", {}
        if group not in VALID_ENGINE_GROUPS:
            return False, f"Invalid engine_group {group!r}; expected one of {sorted(VALID_ENGINE_GROUPS)}", {}
        if time_range not in VALID_TIME_RANGES:
            return False, f"Invalid time_range {time_range!r}; expected one of {sorted(VALID_TIME_RANGES)}", {}
        if not isinstance(domain_filter, str) or not isinstance(exact_phrase, str):
            return False, "domain_filter and exact_phrase must be strings.", {}
        return True, "", {
            "query": query.strip(),
            "engine_group": group,
            "time_range": time_range,
            "domain_filter": domain_filter.strip(),
            "exact_phrase": exact_phrase.strip(),
        }

    if tool_name == "read_webpage":
        extra = set(arguments.keys()) - {"url", "focus_query"}
        if extra:
            return False, f"Unexpected arguments for read_webpage: {sorted(extra)}", {}
        url = arguments.get("url")
        focus_query = arguments.get("focus_query")
        if not isinstance(url, str) or not url.strip().startswith(("http://", "https://")):
            return False, "read_webpage.url must be a valid http:// or https:// URL.", {}
        if not isinstance(focus_query, str) or not focus_query.strip():
            return False, "read_webpage.focus_query must be a non-empty string.", {}
        return True, "", {"url": url.strip(), "focus_query": focus_query.strip()}

    if tool_name == "bash":
        extra = set(arguments.keys()) - {"command"}
        if extra:
            return False, f"Unexpected arguments for bash: {sorted(extra)}", {}
        cmd = arguments.get("command")
        if not isinstance(cmd, str) or not cmd.strip():
            return False, "bash.command must be a non-empty string.", {}
        return True, "", {"command": cmd}

    if tool_name == "ask_user":
        extra = set(arguments.keys()) - {"question", "options"}
        if extra:
            return False, f"Unexpected arguments for ask_user: {sorted(extra)}", {}
        q = arguments.get("question")
        opts = arguments.get("options")
        if not isinstance(q, str) or not q.strip():
            return False, "ask_user.question must be a non-empty string.", {}
        if (
            not isinstance(opts, list)
            or not (2 <= len(opts) <= 5)
            or any(not isinstance(o, str) or not o.strip() for o in opts)
        ):
            return False, "ask_user.options must be a list of 2 to 5 non-empty strings.", {}
        return True, "", {"question": q.strip(), "options": [o.strip() for o in opts]}

    if tool_name == "kb_commit_discovery":
        required_keys = {
            "category_slug",
            "goal_proposition",
            "outcome_type",
            "winning_conclusion",
            "verified_evidence",
            "educational_refutation_map",
            "volatility_class",
            "valid_until",
        }
        missing = required_keys - set(arguments.keys())
        extra = set(arguments.keys()) - required_keys
        if missing:
            return False, f"Missing required fields for kb_commit_discovery: {sorted(missing)}", {}
        if extra:
            return False, f"Unexpected fields for kb_commit_discovery: {sorted(extra)}", {}

        slug = arguments["category_slug"]
        if not isinstance(slug, str) or not _SLUG_RE.match(slug):
            return False, f"Invalid category_slug: {slug!r}", {}
        if not isinstance(arguments["goal_proposition"], str) or len(arguments["goal_proposition"].strip()) < 5:
            return False, "goal_proposition must be a string with at least 5 characters.", {}
        if arguments["outcome_type"] not in VALID_OUTCOME_TYPES:
            return False, f"Invalid outcome_type: {arguments['outcome_type']!r}", {}
        if not isinstance(arguments["winning_conclusion"], str) or len(arguments["winning_conclusion"].strip()) < 10:
            return False, "winning_conclusion must be a string with at least 10 characters.", {}

        ev = arguments["verified_evidence"]
        if not isinstance(ev, list) or not ev:
            return False, "verified_evidence must be a non-empty list of {source, v_quote} objects.", {}
        for item in ev:
            if (
                not isinstance(item, dict)
                or set(item.keys()) != {"source", "v_quote"}
                or not isinstance(item["source"], str)
                or not item["source"].strip()
                or not isinstance(item["v_quote"], str)
                or len(item["v_quote"].strip()) < 5
            ):
                return False, "Each verified_evidence item must have non-empty `source` and `v_quote` (>=5 chars).", {}

        ref_map = arguments["educational_refutation_map"]
        if not isinstance(ref_map, list):
            return False, "educational_refutation_map must be a list.", {}
        for item in ref_map:
            if (
                not isinstance(item, dict)
                or set(item.keys()) != {"defeated_argument", "why_it_failed"}
                or not isinstance(item["defeated_argument"], str)
                or len(item["defeated_argument"].strip()) < 3
                or not isinstance(item["why_it_failed"], str)
                or len(item["why_it_failed"].strip()) < 5
            ):
                return False, "Each educational_refutation_map item must have `defeated_argument` and `why_it_failed`.", {}

        if arguments["volatility_class"] not in VALID_VOLATILITY_CLASSES:
            return False, f"Invalid volatility_class: {arguments['volatility_class']!r}", {}
        valid_until = arguments["valid_until"]
        if not isinstance(valid_until, str) or not _ISO_UTC_RE.match(valid_until):
            return False, f"valid_until must be ISO-8601 UTC timestamp, got {valid_until!r}", {}

        return True, "", copy.deepcopy(arguments)

    return False, f"Unhandled tool: {tool_name!r}", {}


__all__ = [
    "ARBITER_COMMIT_TOOL_NAMES",
    "DEFAULT_CONTRACTS_PATH",
    "READ_ONLY_TOOL_NAMES",
    "VALID_ENGINE_GROUPS",
    "VALID_OUTCOME_TYPES",
    "VALID_TIME_RANGES",
    "VALID_VOLATILITY_CLASSES",
    "compute_file_sha256",
    "get_arbiter_commit_tools",
    "get_read_only_tools",
    "get_compact_tool_schemas",
    "load_tool_contracts",
    "validate_tool_call_arguments",
]


def get_compact_tool_schemas(
    *, include_ask_user: bool = False, description_chars: int = 0
) -> list[dict[str, Any]]:
    """Token-lean projection of the frozen contracts for *training* and *eval* prompts.

    Measured with the real Qwen2.5 tokenizer: the full 5-schema block is 1289 tokens against a
    ~600-token Persian prompt, i.e. 68% of every tool row is schema boilerplate and a single
    training row ends up 8.8% supervised. Keeping every tool NAME and argument NAME (that is what
    has to be learned) while dropping long descriptions cuts the block to ~1/3 without touching
    the permission boundary: names, required lists and enums are all preserved verbatim, and this
    function can only ever read `read_only_tools`.
    """
    tools = get_read_only_tools(include_ask_user=include_ask_user)
    compact: list[dict[str, Any]] = []
    for tool in tools:
        fn = tool["function"]
        props = {}
        for key, spec in (fn.get("parameters", {}).get("properties") or {}).items():
            lean = {k: v for k, v in spec.items() if k in ("type", "enum", "minimum", "maximum")}
            if description_chars and spec.get("description"):
                lean["description"] = str(spec["description"])[:description_chars]
            props[key] = lean or {"type": "string"}
        entry: dict[str, Any] = {"name": fn["name"]}
        if description_chars and fn.get("description"):
            entry["description"] = str(fn["description"])[:description_chars]
        compact.append(
            {
                "type": "function",
                "function": {
                    **entry,
                    "parameters": {
                        "type": "object",
                        "properties": props,
                        "required": list(fn.get("parameters", {}).get("required") or []),
                    },
                },
            }
        )
    return compact
