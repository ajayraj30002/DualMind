from typing import Any, Dict, List, Optional
from tavily import TavilyClient
from ..config import Config

# Initialize Tavily client
tavily_client = TavilyClient(api_key=Config.TAVILY_API_KEY)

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


def search_open_domain(
    question: str,
    top_k: int = 5,
    search_depth: str = "basic",
    *,
    include_domains: Optional[List[str]] = None,
    exclude_domains: Optional[List[str]] = None,
    topic: str = "general",
) -> List[Dict[str, Any]]:
    """Search the web using Tavily API with low-signal aggregator exclusions."""
    try:
        depth = "advanced" if search_depth == "advanced" else "basic"
        excluded = list(exclude_domains) if exclude_domains is not None else list(LOW_QUALITY_WEB_DOMAINS)
        search_kwargs: Dict[str, Any] = {
            "query": question,
            "search_depth": depth,
            "include_answer": False,
            "include_raw_content": False,
            "max_results": top_k,
            "exclude_domains": excluded,
        }
        if topic and topic != "general":
            search_kwargs["topic"] = topic
        if include_domains:
            search_kwargs["include_domains"] = list(include_domains)

        try:
            response = tavily_client.search(**search_kwargs)
        except TypeError:
            for opt_key in ("exclude_domains", "include_domains", "topic"):
                search_kwargs.pop(opt_key, None)
            response = tavily_client.search(**search_kwargs)

        documents = []
        for result in response.get("results", []):
            documents.append({
                "content": result.get("content", ""),
                "url": result.get("url", ""),
                "title": result.get("title", ""),
                "published_date": result.get("published_date", ""),
                "score": result.get("score", 0),
                "type": "open_domain",
                "source_type": "Web Search",
                "provider": "tavily",
            })

        return documents

    except Exception as e:
        print(f"Tavily search error: {e}")
        return []


def extract_web_pages_tavily(urls: List[str], *, max_chars_per_url: int = 3000) -> Dict[str, str]:
    """Optionally extract richer page text for top winning URLs via Tavily /extract."""
    clean_urls = [str(u).strip() for u in (urls or []) if str(u).strip().startswith("http")]
    if not clean_urls or not getattr(Config, "TAVILY_API_KEY", None):
        return {}
    extract_fn = getattr(tavily_client, "extract", None)
    if not callable(extract_fn):
        return {}
    try:
        resp = extract_fn(urls=clean_urls[:3])
        out: Dict[str, str] = {}
        for item in (resp or {}).get("results", []) if isinstance(resp, dict) else []:
            u = str(item.get("url") or "").strip()
            raw = str(item.get("raw_content") or item.get("content") or "").strip()
            if u and raw:
                out[u] = raw[:max_chars_per_url]
        return out
    except Exception as e:
        print(f"Tavily extract skipped: {e}")
        return {}
