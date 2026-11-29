"""URL canonicalization, deduplication keys, domain credibility scoring & SSRF protection.

Security & IR invariants (backed by Phase 4 web research):
1. Strip fragments (`#...`), default ports (`:80` / `:443`), and analytics/session tracking
   params (`utm_*`, `fbclid`, `gclid`, `msclkid`, `dclid`, `mc_*`, `ref`, `source`,
   `phpsessid`, etc.), while preserving semantic query params (`q`, `id`, `page`, `v`).
2. Strict SSRF validation before EVERY outbound fetch AND every redirect hop:
   - Only `http://` and `https://` allowed (blocks `file://`, `ftp://`, `gopher://`, `javascript:`).
   - Rejects embedded credentials (`user:pass@host`).
   - Blocks loopback, RFC-1918 private, link-local, cloud-metadata (`169.254.169.254`),
     multicast, reserved, unspecified, and IPv4-mapped IPv6 (`::ffff:127.0.0.1`) addresses.
"""

from __future__ import annotations

import ipaddress
import posixpath
import socket
from typing import Final
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

TRACKING_PARAM_EXACT: Final[frozenset[str]] = frozenset(
    {
        "gclid",
        "fbclid",
        "msclkid",
        "dclid",
        "yclid",
        "ref",
        "ref_src",
        "ref_url",
        "source",
        "igshid",
        "si",
        "mkt_tok",
        "zanpid",
        "_ga",
        "_gl",
        "_gid",
        "_hsenc",
        "_hsmi",
        "phpsessid",
        "jsessionid",
        "sid",
        "spm",
        "ved",
        "ei",
        "usg",
    }
)

TRACKING_PARAM_PREFIXES: Final[tuple[str, ...]] = (
    "utm_",
    "mc_",
    "oly_",
    "ga_",
    "fb_",
    "hsa_",
)

HIGH_CREDIBILITY_DOMAINS: Final[frozenset[str]] = frozenset(
    {
        "wikipedia.org",
        "wikidata.org",
        "arxiv.org",
        "who.int",
        "un.org",
        "worldbank.org",
        "imf.org",
        "cbi.ir",
        "amar.org.ir",
        "python.org",
        "docs.python.org",
        "pytorch.org",
        "huggingface.co",
        "github.com",
        "developer.mozilla.org",
        "w3.org",
        "rfc-editor.org",
        "nature.com",
        "science.org",
        "ieee.org",
        "acm.org",
        "reuters.com",
        "apnews.com",
        "bbc.com",
        "bbc.co.uk",
        "irna.ir",
        "isna.ir",
        "mehrnews.com",
        "tasnimnews.com",
        "zoomit.ir",
        "digiato.com",
    }
)

HIGH_CREDIBILITY_TLDS: Final[tuple[str, ...]] = (
    ".gov",
    ".edu",
    ".gov.ir",
    ".ac.ir",
    ".ac.uk",
    ".edu.au",
    ".org.ir",
)

LOW_CREDIBILITY_DOMAINS: Final[frozenset[str]] = frozenset(
    {
        "pinterest.com",
        "quora.com",
        "answers.com",
        "ehow.com",
        "wikihow.com",
    }
)

_BLOCKED_HOSTNAMES: Final[frozenset[str]] = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata.google.internal",
        "metadata",
    }
)

_BLOCKED_HOSTNAME_SUFFIXES: Final[tuple[str, ...]] = (
    ".local",
    ".localhost",
    ".internal",
    ".localdomain",
    ".home.arpa",
)


class SSRFBlockedError(ValueError):
    """Raised when a URL fails SSRF safety checks."""


def _is_tracking_param(key: str) -> bool:
    low = key.lower()
    if low in TRACKING_PARAM_EXACT:
        return True
    return any(low.startswith(prefix) for prefix in TRACKING_PARAM_PREFIXES)


def canonicalize_url(url: str) -> str:
    """Return an RFC-3986 normalized canonical URL with tracking params & fragments stripped."""
    raw = (url or "").strip()
    if not raw:
        return ""
    parts = urlsplit(raw)
    scheme = (parts.scheme or "https").lower()
    if scheme not in {"http", "https"}:
        return raw

    host = (parts.hostname or "").lower().rstrip(".")
    if not host:
        return raw

    try:
        port = parts.port
    except ValueError:
        return raw
    if (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        port = None

    host_fmt = f"[{host}]" if ":" in host else host
    netloc = host_fmt if port is None else f"{host_fmt}:{port}"

    # Normalize dot segments (`a/b/../c` -> `a/c`) while preserving leading slash
    raw_path = parts.path or "/"
    norm_path = posixpath.normpath(raw_path)
    if not norm_path.startswith("/"):
        norm_path = "/" + norm_path
    if norm_path != "/" and raw_path.endswith("/") and not norm_path.endswith("/"):
        pass  # Canonical rule: drop trailing slash on non-root paths
    norm_path = norm_path.rstrip("/") or "/"

    clean_pairs = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not _is_tracking_param(k)
    ]
    clean_pairs.sort(key=lambda kv: (kv[0].lower(), kv[1]))
    query = urlencode(clean_pairs, doseq=True)

    return urlunsplit((scheme, netloc, norm_path, query, ""))


def dedup_url_key(url: str) -> str:
    """Aggressive deduplication key normalizing scheme (`http`/`https`) and leading `www.`."""
    canon = canonicalize_url(url)
    if not canon:
        return ""
    parts = urlsplit(canon)
    host = (parts.hostname or "").lower()
    if host.startswith("www.") and len(host) > 4:
        host = host[4:]
    port = parts.port
    if port in {80, 443}:
        port = None
    host_fmt = f"[{host}]" if ":" in host else host
    netloc = host_fmt if port is None else f"{host_fmt}:{port}"
    return f"{netloc}{parts.path or '/'}?{parts.query}" if parts.query else f"{netloc}{parts.path or '/'}"


def extract_domain(url: str) -> str:
    """Return normalized lowercase hostname without leading `www.`."""
    parts = urlsplit((url or "").strip())
    host = (parts.hostname or "").lower().rstrip(".")
    if host.startswith("www.") and len(host) > 4:
        return host[4:]
    return host


def score_domain_credibility(url: str) -> float:
    """Assign a transparent baseline credibility score in [0.25, 0.95] from domain authority."""
    domain = extract_domain(url)
    if not domain:
        return 0.30

    if domain in LOW_CREDIBILITY_DOMAINS or any(
        domain.endswith("." + d) for d in LOW_CREDIBILITY_DOMAINS
    ):
        return 0.40

    if any(domain.endswith(tld) for tld in HIGH_CREDIBILITY_TLDS):
        return 0.92

    if domain in HIGH_CREDIBILITY_DOMAINS or any(
        domain.endswith("." + d) for d in HIGH_CREDIBILITY_DOMAINS
    ):
        return 0.88

    if urlsplit(url).scheme.lower() == "https":
        return 0.65
    return 0.50


def _check_ip_address_safe(ip_str: str) -> None:
    """Reject any non-globally-routable IPv4 or IPv6 address (including IPv4-mapped IPv6)."""
    ip = ipaddress.ip_address(ip_str)
    # Unwrap IPv4-mapped IPv6 (e.g. ::ffff:127.0.0.1 or ::ffff:169.254.169.254)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped

    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    ):
        raise SSRFBlockedError(f"Blocked non-public IP address: {ip}")


def validate_ssrf_url(
    url: str,
    *,
    allow_private_ips: bool = False,
    resolve_dns: bool = True,
) -> str:
    """Validate that a URL is safe against SSRF before opening any outbound connection.

    Raises `SSRFBlockedError` if scheme, host, credentials, IP literal, or resolved DNS
    IP violates public-internet safety rules. Returns the stripped URL on success.
    """
    raw = (url or "").strip()
    if not raw:
        raise SSRFBlockedError("Empty URL is not allowed.")

    parts = urlsplit(raw)
    scheme = (parts.scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise SSRFBlockedError(f"Unsupported or unsafe URL scheme: {scheme!r}")

    if parts.username is not None or parts.password is not None:
        raise SSRFBlockedError("Credentials embedded in URL are not allowed.")

    host = (parts.hostname or "").lower().rstrip(".")
    if not host:
        raise SSRFBlockedError("URL is missing a hostname.")

    # Verify port is valid integer if provided
    try:
        port = parts.port
    except ValueError as exc:
        raise SSRFBlockedError(f"Invalid port in URL: {exc}") from exc

    if allow_private_ips:
        return raw

    if host in _BLOCKED_HOSTNAMES or any(host.endswith(suf) for suf in _BLOCKED_HOSTNAME_SUFFIXES):
        raise SSRFBlockedError(f"Blocked internal/local hostname: {host!r}")

    # Direct IP literal check (IPv4, IPv6, and IPv4-mapped IPv6)
    parsed_ip: str | None = None
    try:
        ipaddress.ip_address(host)
        parsed_ip = host
    except ValueError:
        # Also catch POSIX numeric/octal/hex/shorthand IPv4 forms (`127.1`, `0177.0.0.1`, `0x7f000001`, `2130706433`)
        try:
            packed = socket.inet_aton(host)
            parsed_ip = str(ipaddress.IPv4Address(packed))
        except OSError:
            parsed_ip = None

    if parsed_ip is not None:
        _check_ip_address_safe(parsed_ip)
        return raw

    if resolve_dns:
        lookup_port = port or (443 if scheme == "https" else 80)
        try:
            infos = socket.getaddrinfo(host, lookup_port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise SSRFBlockedError(f"DNS resolution failed for {host!r}: {exc}") from exc
        if not infos:
            raise SSRFBlockedError(f"No DNS records resolved for {host!r}")
        for info in infos:
            sockaddr = info[4]
            if sockaddr:
                _check_ip_address_safe(sockaddr[0])

    return raw
