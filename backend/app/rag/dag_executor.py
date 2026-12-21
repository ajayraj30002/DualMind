"""
Parallel Execution DAG Runner for the 4-Tier Intent Pipeline.

Executes independent DAG steps (`depends_on: []`) concurrently using `asyncio.gather`
before running dependent synthesis steps.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set

from ..routing.taxonomy import DAGStep, ExecutionDAG, IntentClass, RetrievalScope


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
) -> Dict[str, Any]:
    """Execute one retrieval step off the event loop."""
    scope = step.retrieval_scope
    allow_closed = search_type != "open"
    allow_web = search_type != "closed"

    closed_out: List[Dict[str, Any]] = []
    open_out: List[Dict[str, Any]] = []

    target_files = [f for f in (filenames or []) if f]
    if not target_files and filename:
        target_files = [filename]

    async def _run_closed(fn: Callable[..., List[Dict[str, Any]]], top_k_single: int, top_k_per_file: int) -> List[Dict[str, Any]]:
        if len(target_files) > 1:
            per_file_res = await asyncio.gather(
                *(asyncio.to_thread(fn, step.query, user_id, top_k=top_k_per_file, filename=fn_item) for fn_item in target_files),
                return_exceptions=True,
            )
            merged: List[Dict[str, Any]] = []
            for r in per_file_res:
                if isinstance(r, list):
                    merged.extend(r)
            return merged
        single = target_files[0] if len(target_files) == 1 else filename
        return await asyncio.to_thread(fn, step.query, user_id, top_k=top_k_single, filename=single)

    if scope == RetrievalScope.LOCAL_FACT_RAG and allow_closed:
        closed_out = await _run_closed(local_search_fn, 8, 5)
    elif scope == RetrievalScope.GLOBAL_SYNTHESIS_GRAPHRAG and allow_closed:
        closed_out = await _run_closed(graph_search_fn, 8, 5)
    elif scope == RetrievalScope.LIVE_WEB and allow_web:
        open_out = await asyncio.to_thread(web_search_fn, step.query, top_k=4)
    elif scope == RetrievalScope.HYBRID_RAG_WEB:
        tasks = []
        if allow_closed:
            fn = graph_search_fn if step.intent in (IntentClass.DEEP_RESEARCH, IntentClass.GRAPH_RAG) else local_search_fn
            tasks.append(("closed", _run_closed(fn, 6, 4)))
        if allow_web:
            tasks.append(("open", asyncio.to_thread(web_search_fn, step.query, top_k=4)))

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
