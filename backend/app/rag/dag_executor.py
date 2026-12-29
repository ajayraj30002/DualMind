"""
Parallel Execution DAG Runner for the 4-Tier Intent Pipeline.

Executes independent DAG steps (`depends_on: []`) concurrently using `asyncio.gather`
before running dependent synthesis steps.
"""
from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set

from ..routing.taxonomy import DAGStep, ExecutionDAG, IntentClass, RetrievalScope


_LEAD_IN_RE = re.compile(
    r"^(?:according\s+to\s+[^,]+,\s*|strictly\s+from\s+[^,]+,\s*|based\s+on\s+[^,]+,\s*)",
    re.IGNORECASE,
)
_MULTI_INTERROGATIVE_SPLIT_RE = re.compile(
    r"(?:,\s*(?:and\s+)?|\s+and\s+|\?\s+|;\s*)(?=(?:what|which|how|when|where|who|why|explain|describe|list|compare)\b)",
    re.IGNORECASE,
)
_ENTITY_LIST_RE = re.compile(
    r"^(?P<topic>.{6,95}?)\b(?:for|about|regarding|between|across|among|from)\s+(?P<items>.+?)[?.!]*$",
    re.IGNORECASE,
)
_TOPIC_STOPWORDS = frozenset({
    "what", "which", "how", "who", "when", "where", "why", "are", "is", "was", "were",
    "did", "do", "does", "the", "a", "an", "and", "or", "of", "in", "on", "to", "for",
    "cited", "mentioned", "stated", "shown", "according", "tell", "me", "give", "find",
})


def _expand_compound_retrieval_queries(query: str) -> List[str]:
    """
    Break multi-part or multi-entity questions into focused retrieval sub-queries
    so secondary topics/entities are not drowned out in a single embedding lookup.
    Always retains the original query at index 0.
    """
    q = (query or "").strip()
    if not q:
        return [q]

    stripped = _LEAD_IN_RE.sub("", q).strip()
    subqueries: List[str] = []

    # 1. Multi-interrogative clauses ("what X happened with A, what Y trigger B, and what Z...")
    clauses = [c.strip(" ?.,;") for c in _MULTI_INTERROGATIVE_SPLIT_RE.split(stripped) if len(c.strip().split()) >= 3]
    if len(clauses) >= 2:
        subqueries = clauses[:3]
    elif len(q) >= 45:
        # 2. Multi-entity/topic enumeration ("metrics cited for A, B, and C")
        m = _ENTITY_LIST_RE.match(stripped)
        if m:
            raw_items = m.group("items").strip()
            if "," in raw_items and re.search(r"\band\b", raw_items, re.IGNORECASE):
                parts = [
                    re.sub(r"^\s*and\s+", "", p.strip(" ,;?.!"), flags=re.IGNORECASE).strip()
                    for p in re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", raw_items)
                ]
                parts = [p for p in parts if len(p.split()) >= 2]
                if len(parts) >= 3:
                    topic_words = [
                        w for w in re.findall(r"[A-Za-z0-9']+", m.group("topic"))
                        if w.lower() not in _TOPIC_STOPWORDS and len(w) >= 2
                    ][:4]
                    topic_ctx = " ".join(topic_words)
                    if len(parts) > 3:
                        mid = len(parts) // 2
                        grouped = [" ".join(parts[:mid]), " ".join(parts[mid:])]
                    else:
                        grouped = parts
                    subqueries = [f"{p} {topic_ctx}".strip() for p in grouped[:3]]

    out = [q]
    seen_low = {q.lower()}
    for sq in subqueries:
        low = sq.lower()
        if low not in seen_low:
            seen_low.add(low)
            out.append(sq)
    return out


@dataclass
class DAGExecutionResult:
    closed_results: List[Dict[str, Any]] = field(default_factory=list)
    open_results: List[Dict[str, Any]] = field(default_factory=list)
    executed_steps: List[str] = field(default_factory=list)
    step_notes: Dict[str, str] = field(default_factory=dict)


async def _run_step(
    step: DAGStep,
    user_id: str,
    filename: Optional[str],
    search_type: str,
    local_search_fn: Callable[..., List[Dict[str, Any]]],
    graph_search_fn: Callable[..., List[Dict[str, Any]]],
    web_search_fn: Callable[..., List[Dict[str, Any]]],
    filenames: Optional[List[str]] = None,
    deep_research: bool = False,
) -> Dict[str, Any]:
    """Execute one retrieval step off the event loop."""
    scope = step.retrieval_scope
    allow_closed = search_type != "open"
    allow_web = search_type != "closed"
    is_deep = bool(deep_research) or (step.intent == IntentClass.DEEP_RESEARCH)
    web_k = 8 if is_deep else 5
    doc_single_k, doc_multi_k = (12, 8) if is_deep else (10, 7)
    hyb_single_k, hyb_multi_k = (12, 8) if is_deep else (8, 6)

    closed_out: List[Dict[str, Any]] = []
    open_out: List[Dict[str, Any]] = []

    target_files = [f for f in (filenames or []) if f]
    if not target_files and filename:
        target_files = [filename]

    sub_queries = _expand_compound_retrieval_queries(step.query)

    async def _run_closed(fn: Callable[..., List[Dict[str, Any]]], top_k_single: int, top_k_per_file: int) -> List[Dict[str, Any]]:
        file_targets: List[Optional[str]] = list(target_files) if len(target_files) > 1 else [target_files[0] if target_files else filename]
        per_call_k = top_k_per_file if len(file_targets) > 1 else top_k_single
        if len(sub_queries) > 1:
            per_call_k = max(4, min(per_call_k, 5))

        call_specs = [(q_idx, q_txt, f_item) for q_idx, q_txt in enumerate(sub_queries) for f_item in file_targets]
        gathered = await asyncio.gather(
            *(asyncio.to_thread(fn, q_txt, user_id, top_k=per_call_k, filename=f_item) for _, q_txt, f_item in call_specs),
            return_exceptions=True,
        )
        merged: List[Dict[str, Any]] = []
        for (q_idx, _, _), res in zip(call_specs, gathered):
            if isinstance(res, list):
                for item in res:
                    tagged = dict(item)
                    tagged["_subquery_idx"] = q_idx
                    merged.append(tagged)
        return merged

    if scope == RetrievalScope.LOCAL_FACT_RAG and allow_closed:
        closed_out = await _run_closed(local_search_fn, doc_single_k, doc_multi_k)
    elif scope == RetrievalScope.GLOBAL_SYNTHESIS_GRAPHRAG and allow_closed:
        closed_out = await _run_closed(graph_search_fn, doc_single_k, doc_multi_k)
    elif scope == RetrievalScope.LIVE_WEB and allow_web:
        open_out = await asyncio.to_thread(web_search_fn, step.query, top_k=web_k)
    elif scope == RetrievalScope.HYBRID_RAG_WEB:
        tasks = []
        if allow_closed:
            fn = graph_search_fn if step.intent in (IntentClass.DEEP_RESEARCH, IntentClass.GRAPH_RAG) else local_search_fn
            tasks.append(("closed", _run_closed(fn, hyb_single_k, hyb_multi_k)))
        if allow_web:
            tasks.append(("open", asyncio.to_thread(web_search_fn, step.query, top_k=web_k)))

        if tasks:
            gathered = await asyncio.gather(*(t[1] for t in tasks), return_exceptions=True)
            for (kind, _), res in zip(tasks, gathered):
                if isinstance(res, Exception):
                    print(f"DAG hybrid sub-task ({kind}) error: {res}")
                    continue
                if kind == "closed":
                    closed_out.extend(res or [])
                else:
                    open_out.extend(res or [])

    return {
        "step_id": step.id,
        "closed": closed_out,
        "open": open_out,
    }


async def execute_dag_retrieval(
    dag: ExecutionDAG,
    user_id: str,
    filename: Optional[str],
    search_type: str,
    local_search_fn: Callable[..., List[Dict[str, Any]]],
    graph_search_fn: Callable[..., List[Dict[str, Any]]],
    web_search_fn: Callable[..., List[Dict[str, Any]]],
    filenames: Optional[List[str]] = None,
    deep_research: bool = False,
) -> DAGExecutionResult:
    """
    Execute retrieval steps in topological waves.
    Steps with satisfied `depends_on` run in parallel via `asyncio.gather`.
    """
    result = DAGExecutionResult()
    if not dag.steps:
        return result

    remaining: Dict[str, DAGStep] = {s.id: s for s in dag.steps}
    completed: Set[str] = set()

    # Topological wave execution (bounded to prevent cycles)
    max_waves = len(remaining) + 1
    for _ in range(max_waves):
        if not remaining:
            break

        ready = [
            step
            for step in remaining.values()
            if all(dep in completed for dep in step.depends_on)
        ]
        # Break any malformed dependency cycle safely by running remaining steps
        if not ready:
            ready = list(remaining.values())

        wave_outputs = await asyncio.gather(
            *(
                _run_step(
                    step=step,
                    user_id=user_id,
                    filename=filename,
                    search_type=search_type,
                    local_search_fn=local_search_fn,
                    graph_search_fn=graph_search_fn,
                    web_search_fn=web_search_fn,
                    filenames=filenames,
                    deep_research=deep_research,
                )
                for step in ready
            ),
            return_exceptions=True,
        )

        for step, out in zip(ready, wave_outputs):
            completed.add(step.id)
            remaining.pop(step.id, None)
            result.executed_steps.append(step.id)
            if isinstance(out, Exception):
                result.step_notes[step.id] = f"error: {out}"
                continue
            result.closed_results.extend(out.get("closed", []))
            result.open_results.extend(out.get("open", []))
            result.step_notes[step.id] = (
                f"closed={len(out.get('closed', []))}, open={len(out.get('open', []))}"
            )

    return result
