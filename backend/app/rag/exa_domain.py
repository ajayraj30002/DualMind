"""
Exa REST Search Client (`api.exa.ai`) for DualMind Ultra Deep Research.

Uses direct REST over `httpx` so DualMind maintains granular control over neural/auto
retrieval, domain/category filtering, highlights, and parallel execution without MCP overhead.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import httpx

from ..config import Config, sanitize_error_message

try:
    from .open_domain import LOW_QUALITY_WEB_DOMAINS
except ImportError:
    LOW_QUALITY_WEB_DOMAINS = (
        "askfuzz.ai",
        "veoaifree.com",
        "edgepedia.org",
        "layer3labs.io",
        "metadesignsolutions.com",
        "nacionale.com",
        "felloai.com",
        "nextomoro.com",
        "digifella.github.io",
    )

logger = logging.getLogger(__name__)

_EXA_SEARCH_URL = "https://api.exa.ai/search"


def search_exa_domain(
    query: str,
    top_k: int = 6,
    *,
    category: Optional[str] = None,
    include_domains: Optional[List[str]] = None,
    exclude_domains: Optional[List[str]] = None,
    search_type: str = "auto",
    max_chars: int = 2400,
    timeout: float = 12.0,
) -> List[Dict[str, Any]]:
    """Query Exa Search REST API and normalize hits into DualMind web source records."""
    api_key = Config.get_exa_key()
    if not api_key or not (query or "").strip():
        return []

    excluded = list(exclude_domains) if exclude_domains is not None else list(LOW_QUALITY_WEB_DOMAINS)
    payload: Dict[str, Any] = {
        "query": query.strip(),
        "type": search_type or "auto",
        "numResults": max(1, min(int(top_k or 6), 10)),
        "excludeDomains": excluded,
        "contents": {
            "text": {"maxCharacters": max_chars},
            "highlights": {"numSentences": 4, "highlightsPerUrl": 2},
        },
    }
    if category:
        payload["category"] = category
    if include_domains:
        payload["includeDomains"] = list(include_domains)

    try:
        resp = httpx.post(
            _EXA_SEARCH_URL,
            headers={
                "x-api-key": api_key,
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json() if resp.content else {}
    except Exception as exc:
        logger.warning("Exa search warning: %s", sanitize_error_message(exc))
        return []

    results = data.get("results") or []
    docs: List[Dict[str, Any]] = []
    for idx, item in enumerate(results):
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not url:
            continue
        text = str(item.get("text") or "").strip()
        highlights = item.get("highlights") or []
        if not text and isinstance(highlights, list):
            text = " ... ".join(str(h).strip() for h in highlights if h)
        elif isinstance(highlights, list) and highlights and len(text) < 400:
            joined_hi = " ... ".join(str(h).strip() for h in highlights if h)
            if len(joined_hi) > len(text):
                text = joined_hi
        if not text:
            text = str(item.get("summary") or item.get("title") or "").strip()

        raw_score = item.get("score")
        score = float(raw_score) if raw_score is not None else max(0.35, 0.92 - idx * 0.06)
        pub_raw = str(item.get("publishedDate") or "").strip()
        pub_date = pub_raw[:10] if len(pub_raw) >= 10 else pub_raw

        docs.append({
            "content": text[:max_chars],
            "url": url,
            "title": str(item.get("title") or url).strip(),
            "published_date": pub_date,
            "score": score,
            "type": "open_domain",
            "source_type": "Web Search",
            "provider": "exa",
            "lane": category or "neural",
        })

    return docs
