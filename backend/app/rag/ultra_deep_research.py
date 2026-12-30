"""
Ultra Deep Research Pipeline (Strictly UI-Triggered via `+ -> Deep Research`).

Architecture:
  1. Decompose the user's question into `n <= 3` orthogonal search angles specialized by
     web feed domain & search engine:
       - Lane 1 (`official_specs`, Tavily general/advanced, top_k=6): Primary documentation,
         specs, standards, vendor engineering references, and authoritative domains.
       - Lane 2 (`research_neural`, Exa neural/auto, top_k=6): Research papers, technical
         architectures, GitHub/benchmark analyses, and non-obvious semantic sources (falls
         back cleanly to Tavily if EXA_API_KEY is unconfigured or unavailable).
       - Lane 3 (`news_discourse`, Tavily news + optional Exa news/analysis, top_k=6):
         Recent industry developments, trade-offs, benchmarks, and practitioner caveats.
  2. Run all `n` web searches + optional session-isolated PDF/GraphRAG concurrently.
  3. Globally deduplicate by canonical URL, reward cross-engine corroboration (Tavily + Exa),
     enforce per-domain diversity caps (`max_per_domain=2`), optionally enrich truncated top
     hits via Tavily `/extract`, and rank via Cohere `rerank-v3.5` (or local authority ranker).
  4. Synthesize a high-reasoning, structured, inline-cited report (`DEEP_REASONING`).
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from ..config import Config
from .exa_domain import search_exa_domain
try:
    from .open_domain import extract_web_pages_tavily, search_open_domain
except ImportError:
    def search_open_domain(question: str, top_k: int = 5, search_depth: str = "basic", **_kwargs):
        return []

    def extract_web_pages_tavily(urls: List[str], **_kwargs) -> Dict[str, str]:
        return {}
from .prompts import DUALMIND_CORE_PERSONA, format_conversation_context, format_style_block

logger = logging.getLogger(__name__)

_TRACKING_PARAM_PREFIXES = ("utm_", "fbclid", "gclid", "mc_cid", "mc_eid", "ref", "source")

_OFFICIAL_TECH_DOMAINS = [
    "github.com",
    "arxiv.org",
    "docs.python.org",
    "postgresql.org",
    "kubernetes.io",
    "ietf.org",
    "w3.org",
    "developer.mozilla.org",
    "learn.microsoft.com",
    "cloud.google.com",
    "docs.aws.amazon.com",
    "openai.com",
    "anthropic.com",
    "huggingface.co",
]

_PRACTITIONER_BENCH_DOMAINS = [
    "martinfowler.com",
    "engineering.fb.com",
    "netflixtechblog.com",
    "stripe.com",
    "cloudflare.com",
    "vercel.com",
    "supabase.com",
    "substack.com",
    "infoq.com",
    "news.ycombinator.com",
]


@dataclass
class ResearchLane:
    id: str
    label: str
    provider: str  # "tavily" | "exa"
    query: str
    top_k: int = 6
    topic: str = "general"
    category: Optional[str] = None
    include_domains: Optional[List[str]] = None
    search_depth: str = "advanced"


@dataclass
class UltraDeepResult:
    lanes: List[ResearchLane] = field(default_factory=list)
    web_sources: List[Dict[str, Any]] = field(default_factory=list)
    closed_sources: List[Dict[str, Any]] = field(default_factory=list)
    raw_web_count: int = 0
    providers_used: List[str] = field(default_factory=list)


def canonicalize_url(url: str) -> str:
    """Normalize URLs across search engines to catch duplicate pages reliably."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urlparse(raw)
        host = parsed.netloc.lower().removeprefix("www.")
        path = re.sub(r"(?:/index)?\.html?$", "", parsed.path, flags=re.IGNORECASE).rstrip("/") or "/"
        kept_qs = [
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=False)
            if not any(k.lower().startswith(pref) for pref in _TRACKING_PARAM_PREFIXES)
        ]
        query = urlencode(sorted(kept_qs))
        return urlunparse(("https", host, path, "", query, ""))
    except Exception:
        return raw.lower().rstrip("/")


def _default_lanes(question: str, *, has_exa: bool, top_k_per_lane: int = 6) -> List[ResearchLane]:
    """Build 3 orthogonal feed-prioritized lanes when LLM planner is bypassed or unavailable."""
    q = (question or "").strip()
    return [
        ResearchLane(
            id="lane_1",
            label="Official docs, specs & primary sources",
            provider="tavily",
            query=f"{q} official documentation specification overview",
            top_k=top_k_per_lane,
            topic="general",
            search_depth="advanced",
        ),
        ResearchLane(
            id="lane_2",
            label="Research papers, benchmarks & technical analysis",
            provider="exa" if has_exa else "tavily",
            query=f"{q} architecture benchmark evaluation empirical analysis",
            top_k=top_k_per_lane,
            category=None,
            search_depth="advanced",
        ),
        ResearchLane(
            id="lane_3",
            label="Recent developments, trade-offs & field reports",
            provider="tavily",
            query=f"{q} 2025 2026 production trade-offs recent developments",
            top_k=top_k_per_lane,
            topic="news",
            search_depth="advanced",
        ),
    ]


def plan_ultra_deep_queries(
    question: str,
    *,
    conversation_context: Optional[str] = None,
    llm_caller: Optional[Callable[..., str]] = None,
    has_exa: bool = True,
    max_queries: int = 3,
    top_k_per_lane: int = 6,
) -> List[ResearchLane]:
    """
    Split user request into up to `n = 3` non-overlapping sub-queries tailored for distinct
    web feeds (`official_specs`, `research_neural`, `news_discourse`).
    """
    max_n = max(1, min(int(max_queries or 3), 3))
    fallback = _default_lanes(question, has_exa=has_exa, top_k_per_lane=top_k_per_lane)[:max_n]

    if llm_caller is None:
        return fallback

    ctx_tail = (conversation_context or "").strip()[-900:] or "None"
    prompt = (
        "Break this complex user query into up to 3 orthogonal web search angles for a multi-engine "
        "deep research run. Each angle MUST target a distinct evidence feed so results do not overlap:\n"
        "1. `official_specs` (provider `tavily`): authoritative docs, primary reports, standards, core facts\n"
        f"2. `research_neural` (provider `{'exa' if has_exa else 'tavily'}`): papers, benchmarks, deep technical or structural analysis\n"
        "3. `news_discourse` (provider `tavily`, topic `news`): recent 2025/2026 updates, adoption, risks & counter-arguments\n\n"
        f"Recent conversation:\n{ctx_tail}\n\n"
        f'User question: "{question}"\n\n'
        'Return ONLY JSON:\n'
        '{"lanes": [{"id": "official_specs", "query": "...", "focus": "general"}, ...]}'
    )
    try:
        raw = llm_caller(
            system_prompt="You output ONLY strict JSON with 1 to 3 concise search queries.",
            user_prompt=prompt,
            temperature=0.0,
            max_tokens=260,
        )
        cleaned = (raw or "").replace("```json", "").replace("```", "").strip()
        parsed = json.loads(cleaned)
        raw_lanes = parsed.get("lanes") if isinstance(parsed, dict) else None
        if not isinstance(raw_lanes, list) or not raw_lanes:
            return fallback

        lanes: List[ResearchLane] = []
        seen_q = set()
        specs = [
            ("lane_1", "Official docs, specs & primary sources", "tavily", "general"),
            ("lane_2", "Research papers, benchmarks & technical analysis", "exa" if has_exa else "tavily", "general"),
            ("lane_3", "Recent developments & field trade-offs", "tavily", "news"),
        ]
        for idx, item in enumerate(raw_lanes[:max_n]):
            if not isinstance(item, dict):
                continue
            q_txt = str(item.get("query") or "").strip()
            if not q_txt or q_txt.lower() in seen_q:
                continue
            seen_q.add(q_txt.lower())
            lid, label, provider, topic = specs[idx]
            if str(item.get("focus") or "").lower() == "news":
                topic = "news"
            lanes.append(
                ResearchLane(
                    id=lid,
                    label=label,
                    provider=provider,
                    query=q_txt,
                    top_k=top_k_per_lane,
                    topic=topic,
                    search_depth="advanced",
                )
            )
        return lanes or fallback
    except Exception as exc:
        logger.debug("Ultra Deep query planner fallback (%s)", exc)
        return fallback


def dedupe_and_balance_sources(
    sources: List[Dict[str, Any]],
    *,
    query: str = "",
    max_per_domain: int = 2,
    top_n: int = 12,
) -> List[Dict[str, Any]]:
    """
    Merge cross-engine duplicates by canonical URL, reward multi-provider corroboration,
    and enforce per-domain diversity so one domain never dominates the report.
    """
    if not sources:
        return []

    by_canon: Dict[str, Dict[str, Any]] = {}
    corroborated_providers: Dict[str, set] = {}

    for src in sources:
        url = str(src.get("url") or "").strip()
        canon = canonicalize_url(url) or str(src.get("title") or "").strip().lower()
        if not canon:
            continue
        prov = str(src.get("provider") or "web")
        corroborated_providers.setdefault(canon, set()).add(prov)

        existing = by_canon.get(canon)
        if existing is None:
            item = dict(src)
            item["_canon_url"] = canon
            by_canon[canon] = item
        else:
            # Keep the richer content snippet while preserving highest base score
            if len(str(src.get("content") or "")) > len(str(existing.get("content") or "")):
                existing["content"] = src["content"]
            existing["score"] = max(float(existing.get("score") or 0), float(src.get("score") or 0))
            if not existing.get("published_date") and src.get("published_date"):
                existing["published_date"] = src["published_date"]

    q_terms = {w for w in re.findall(r"[a-z0-9]{3,}", (query or "").lower())}
    auth_domains = tuple(_OFFICIAL_TECH_DOMAINS + _PRACTITIONER_BENCH_DOMAINS)

    scored: List[Tuple[float, Dict[str, Any]]] = []
    for canon, item in by_canon.items():
        host = ""
        try:
            host = urlparse(str(item.get("url") or "")).netloc.lower().removeprefix("www.")
        except Exception:
            host = ""
        base = float(item.get("score") or 0.5)
        bonus = 0.0
        # Multi-engine corroboration (returned by BOTH Tavily and Exa) gets priority
        provs = corroborated_providers.get(canon, set())
        if len(provs) > 1:
            bonus += 0.28
            item["corroborated"] = True
        if host.endswith(".edu") or host.endswith(".gov"):
            bonus += 0.24
        elif any(host == d or host.endswith(f".{d}") for d in auth_domains):
            bonus += 0.18
        txt = f"{item.get('title') or ''} {item.get('content') or ''}".lower()
        overlap = sum(1 for t in q_terms if t in txt)
        bonus += min(0.20, overlap * 0.03)
        item["_ultra_score"] = round(base + bonus, 4)
        item["_host"] = host
        scored.append((item["_ultra_score"], item))

    scored.sort(key=lambda pair: pair[0], reverse=True)

    balanced: List[Dict[str, Any]] = []
    domain_counts: Dict[str, int] = {}
    deferred: List[Dict[str, Any]] = []

    for _, item in scored:
        host = item.get("_host") or ""
        cnt = domain_counts.get(host, 0)
        if host and cnt >= max_per_domain:
            deferred.append(item)
            continue
        domain_counts[host] = cnt + 1
        balanced.append(item)
        if len(balanced) >= top_n:
            break

    # If still under top_n after domain diversity cap, top up from deferred hits
    if len(balanced) < top_n and deferred:
        for item in deferred:
            balanced.append(item)
            if len(balanced) >= top_n:
                break

    for item in balanced:
        item.pop("_canon_url", None)
        item.pop("_host", None)
    return balanced


async def execute_ultra_deep_search(
    question: str,
    *,
    user_id: str,
    search_type: str = "hybrid",
    conversation_context: Optional[str] = None,
    filenames: Optional[List[str]] = None,
    closed_search_fn: Optional[Callable[..., List[Dict[str, Any]]]] = None,
    graph_search_fn: Optional[Callable[..., List[Dict[str, Any]]]] = None,
    tavily_search_fn: Optional[Callable[..., List[Dict[str, Any]]]] = None,
    exa_search_fn: Optional[Callable[..., List[Dict[str, Any]]]] = None,
    extract_pages_fn: Optional[Callable[[List[str]], Dict[str, str]]] = None,
    rerank_fn: Optional[Callable[..., List[Dict[str, Any]]]] = None,
    llm_caller: Optional[Callable[..., str]] = None,
    status_cb: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
    top_k_per_lane: int = 6,
    final_web_cap: int = 12,
    enrich_top_pages: int = 2,
) -> UltraDeepResult:
    """
    Execute Ultra Deep Research: split into `n <= 3` specialized parallel web feeds
    (Tavily + Exa) plus optional session-isolated PDF/GraphRAG, dedupe & balance domains,
    enrich truncated top URLs, and cross-encoder rerank.
    """
    has_exa = bool(Config.get_exa_key()) or (exa_search_fn is not None and exa_search_fn is not search_exa_domain)
    t_fn = tavily_search_fn or search_open_domain
    e_fn = exa_search_fn or search_exa_domain
    ex_fn = extract_pages_fn or extract_web_pages_tavily

    lanes = await asyncio.to_thread(
        plan_ultra_deep_queries,
        question,
        conversation_context=conversation_context,
        llm_caller=llm_caller,
        has_exa=has_exa,
        max_queries=3,
        top_k_per_lane=top_k_per_lane,
    )

    if status_cb:
        await status_cb("planning_research", {"lanes": [ln.label for ln in lanes], "count": len(lanes)})

    async def _run_lane(lane: ResearchLane) -> List[Dict[str, Any]]:
        if lane.provider == "exa":
            hits = await asyncio.to_thread(
                e_fn,
                lane.query,
                top_k=lane.top_k,
                category=lane.category,
                include_domains=lane.include_domains,
            )
            if not hits:
                # Graceful fallback to Tavily advanced if Exa key missing/throttled
                hits = await asyncio.to_thread(
                    t_fn,
                    lane.query,
                    top_k=lane.top_k,
                    search_depth="advanced",
                    include_domains=lane.include_domains,
                    topic=lane.topic,
                )
        else:
            hits = await asyncio.to_thread(
                t_fn,
                lane.query,
                top_k=lane.top_k,
                search_depth=lane.search_depth,
                include_domains=lane.include_domains,
                topic=lane.topic,
            )
        out: List[Dict[str, Any]] = []
        for h in hits or []:
            rec = dict(h)
            rec["source_type"] = "Web Search"
            rec["lane"] = lane.id
            out.append(rec)
        return out

    tasks: List[Tuple[str, Any]] = []
    if search_type != "closed":
        for lane in lanes:
            tasks.append((f"web:{lane.id}", _run_lane(lane)))

    doc_targets = [f for f in (filenames or []) if f]
    if search_type != "open" and doc_targets and (graph_search_fn or closed_search_fn):
        doc_fn = graph_search_fn or closed_search_fn
        for fn in doc_targets[:3]:
            tasks.append((f"doc:{fn}", asyncio.to_thread(doc_fn, question, user_id, top_k=10, filename=fn)))

    if status_cb:
        await status_cb(
            "searching_lanes",
            {"queries": [ln.query[:70] for ln in lanes], "exa": has_exa},
        )

    gathered = await asyncio.gather(*(coro for _, coro in tasks), return_exceptions=True)

    raw_web: List[Dict[str, Any]] = []
    raw_closed: List[Dict[str, Any]] = []
    for (tag, _), res in zip(tasks, gathered):
        if isinstance(res, Exception):
            logger.warning("Ultra Deep task %s error: %s", tag, res)
            continue
        if tag.startswith("web:"):
            raw_web.extend(res or [])
        else:
            for d in (res or []):
                item = dict(d)
                item["source_type"] = "PDF Document"
                raw_closed.append(item)

    balanced_web = dedupe_and_balance_sources(
        raw_web,
        query=question,
        max_per_domain=2,
        top_n=max(final_web_cap, 12),
    )

    # Enrich short snippets on top winning URLs via Tavily /extract when available
    if enrich_top_pages > 0 and balanced_web:
        short_urls = [
            s["url"]
            for s in balanced_web[:enrich_top_pages + 2]
            if s.get("url") and len(str(s.get("content") or "")) < 850
        ][:enrich_top_pages]
        if short_urls:
            if status_cb:
                await status_cb("extracting_sources", {"count": len(short_urls)})
            extracted_map = await asyncio.to_thread(ex_fn, short_urls)
            if extracted_map:
                for item in balanced_web:
                    extra_txt = extracted_map.get(item.get("url", ""))
                    if extra_txt and len(extra_txt) > len(str(item.get("content") or "")):
                        item["content"] = extra_txt

    if rerank_fn and len(balanced_web) > 1:
        if status_cb:
            await status_cb("reranking", {"count": len(balanced_web)})
        try:
            reranked_web = await asyncio.to_thread(rerank_fn, question, balanced_web, top_n=min(final_web_cap, len(balanced_web)))
            if reranked_web:
                balanced_web = reranked_web[:final_web_cap]
        except Exception as exc:
            logger.warning("Ultra Deep web rerank warning: %s", exc)
    else:
        balanced_web = balanced_web[:final_web_cap]

    providers_used = sorted({str(s.get("provider") or "tavily") for s in balanced_web})
    return UltraDeepResult(
        lanes=lanes,
        web_sources=balanced_web,
        closed_sources=raw_closed[:12],
        raw_web_count=len(raw_web),
        providers_used=providers_used,
    )


def build_ultra_deep_synthesis_prompts(
    question: str,
    *,
    web_sources: List[Dict[str, Any]],
    closed_sources: List[Dict[str, Any]],
    lanes: List[ResearchLane],
    conversation_context: Optional[str] = None,
    dimensions: Any = None,
) -> Tuple[str, str, float, int]:
    """Build high-reasoning synthesis prompt across multi-lane Tavily/Exa and doc evidence."""
    context_section = format_conversation_context(conversation_context, max_chars=1200, header="Previous conversation")
    today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    parts: List[str] = []
    if lanes:
        lane_lines = "\n".join(f"- [{ln.provider.upper()}] {ln.label}: `{ln.query}`" for ln in lanes)
        parts.append(f"RESEARCH ANGLES EXECUTED (UTC {today_utc}):\n{lane_lines}")

    if closed_sources:
        parts.append("FROM UPLOADED DOCUMENT(S):")
        for s in closed_sources[:12]:
            fname = s.get("filename", "Document")
            parts.append(f"[{fname}]\n{(s.get('content') or '')[:2400]}")

    if web_sources:
        parts.append(f"MULTI-ENGINE WEB EVIDENCE (UTC {today_utc} — cite inline with [1]..[{len(web_sources[:12])}]):")
        base_idx = len(closed_sources[:4]) if closed_sources else 0
        for idx, s in enumerate(web_sources[:12], 1):
            cite_num = base_idx + idx
            url = (s.get("url") or "").strip()
            domain = urlparse(url).netloc.removeprefix("www.") if url else ""
            prov = (s.get("provider") or "web").upper()
            pub = (s.get("published_date") or "").strip()
            meta = ", ".join(b for b in (domain, prov, f"published {pub}" if pub else "") if b)
            parts.append(
                f"[{cite_num}] {s.get('title') or url} ({meta})\nURL: {url}\n{(s.get('content') or '')[:2400]}"
            )

    evidence_block = "\n\n---\n\n".join(parts) if parts else "No external web sources were returned."
    profile = {
        "temperature": 0.25,
        "max_tokens": 4800,
        "talking_style": (
            "Rigorous principal research analyst synthesizing authoritative specs, empirical data, "
            "and recent developments with clear sourcing and trade-offs."
        ),
        "formatting": (
            "Organize cleanly with ## Executive Summary, a Markdown comparison/metrics table when comparing "
            "options or benchmarks, ## Deep Analysis (### subheadings as needed), ## Trade-offs & Caveats, "
            "and ## Key Takeaways. Cite facts inline with plain short bracket markers ([1] or [1][2], never "
            "in backticks, no raw URLs in prose). Never use single # headings."
        ),
    }
    style_block = format_style_block(profile, dimensions=dimensions)

    prompt = f"""{context_section}{evidence_block}

Research Question: "{question}"

ULTRA DEEP RESEARCH INSTRUCTIONS:
1. Synthesize findings across ALL executed research lanes cleanly—anchor every benchmark, date, statistic, organization, and technical claim in the numbered evidence above.
2. Highlight areas of consensus, dissenting benchmarks/caveats, and genuine trade-offs rather than shallow bullet summaries.
3. Keep uploaded document findings strictly separate from external web facts if documents are present.
4. Cite web sources inline using plain bracket markers ([1] or [1][2]) directly before punctuation—never fabricate citations or numbers beyond what sources support.

{style_block}

Comprehensive Research Report:"""

    return DUALMIND_CORE_PERSONA, prompt, 0.25, 4800
