from typing import List, Dict, Any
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
) -> List[Dict[str, Any]]:
    """Search the web using Tavily API with low-signal aggregator exclusions."""
    try:
        depth = "advanced" if search_depth == "advanced" else "basic"
        search_kwargs: Dict[str, Any] = {
            "query": question,
            "search_depth": depth,
            "include_answer": False,
            "include_raw_content": False,
            "max_results": top_k,
            "exclude_domains": list(LOW_QUALITY_WEB_DOMAINS),
        }
        try:
            response = tavily_client.search(**search_kwargs)
        except TypeError:
            search_kwargs.pop("exclude_domains", None)
            response = tavily_client.search(**search_kwargs)

        documents = []
        for result in response.get('results', []):
            documents.append({
                "content": result.get('content', ''),
                "url": result.get('url', ''),
                "title": result.get('title', ''),
                "published_date": result.get('published_date', ''),
                "score": result.get('score', 0),
                "type": "open_domain",
                "source_type": "Web Search",
            })

        return documents
        
    except Exception as e:
        print(f"Tavily search error: {e}")
        return []
