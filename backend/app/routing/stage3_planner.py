"""
Stage 3 — Conversation-Aware Small-LLM Planner & DAG Decomposer (150–300 ms).

Invoked only when Stage 2 flags low confidence (<0.80), multi-label activation,
unresolved conversational coreference, compound multi-intent clauses, or ambiguous
target parameters.

Performs 4 jobs in one strict-JSON structured pass:
  1. Coreference & Follow-Up Resolution
  2. Compound Multi-Intent Decomposition (Execution DAG with parallel/sequential steps)
  3. Clarification Gate
  4. Scoped Tool Pre-Filtering (category names only, never full schemas)
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from ..config import Config
from ..services.model_service import model_service
from .taxonomy import (
    ALL_AMBIGUITY_POLICIES,
    ALL_CAPABILITY_INTENTS,
    ALL_COGNITIVE_GOALS,
    ALL_GROUNDING_POLICIES,
    ALL_KNOWLEDGE_SOURCES,
    ALL_OUTPUT_STYLES,
    ALL_PERSONA_POSTURES,
    ALL_REASONING_MODES,
    INTENT_TO_DEFAULT_SCOPE,
    SCOPED_TOOL_CATALOG,
    AmbiguityPolicy,
    CognitiveGoal,
    DAGStep,
    ExecutionDAG,
    GroundingPolicy,
    IntentClass,
    KnowledgeSource,
    ModelTier,
    OutputStyle,
    PersonaPosture,
    PipelineRequest,
    ReasoningEffort,
    ReasoningMode,
    RetrievalScope,
    RoutingDimensions,
    Stage0Result,
    Stage2Result,
    Stage3Result,
    default_dimensions_for_intent,
)

logger = logging.getLogger(__name__)


class _PlannerStepPayload(BaseModel):
    id: str
    intent: str
    retrieval_scope: str = "none"
    query: str
    tool_categories: List[str] = Field(default_factory=list)
    depends_on: List[str] = Field(default_factory=list)


class _PlannerResponsePayload(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    resolved_query: str
    primary_intent: str
    model_tier: str = "balanced_flagship"
    reasoning_effort: str = "medium"
    clarify_user: bool = False
    clarification_question: Optional[str] = None
    scoped_tools: List[str] = Field(default_factory=list)
    steps: List[_PlannerStepPayload] = Field(default_factory=list)
    cognitive_goal: Optional[str] = None
    secondary_goals: List[str] = Field(default_factory=list)
    knowledge_source: Optional[str] = None
    knowledge_sources: List[str] = Field(default_factory=list)
    grounding_policy: Optional[str] = None
    grounding_policies: List[str] = Field(default_factory=list)
    reasoning_mode: Optional[str] = None
    reasoning_modes: List[str] = Field(default_factory=list)
    ambiguity_policy: Optional[str] = None
    persona_posture: Optional[str] = None
    persona_postures: List[str] = Field(default_factory=list)
    output_style: Optional[str] = None
    output_styles: List[str] = Field(default_factory=list)
    artifact_format: Optional[str] = None


def _safe_enum_list(enum_cls, vals: Optional[List[str]], fallback_single) -> List[Any]:
    out = []
    seen = set()
    for v in (vals or []):
        parsed = _safe_enum(enum_cls, v, None)
        if parsed is not None and parsed.value not in seen:
            seen.add(parsed.value)
            out.append(parsed)
    return out or [fallback_single]


def _safe_enum(enum_cls, val: Optional[str], fallback):
    if not val:
        return fallback
    low = str(val).strip().lower()
    for item in enum_cls:
        if item.value == low:
            return item
    return fallback


def _trim_recent_turns(conversation_context: Optional[str], max_turns: int = 5) -> str:
    if not conversation_context:
        return "None"
    lines = [ln.strip() for ln in conversation_context.strip().splitlines() if ln.strip()]
    recent = lines[-(max_turns * 2) :]
    return "\n".join(recent)[-1800:] or "None"


def _scoped_catalog_for_request(request: PipelineRequest) -> Dict[str, str]:
    """Filter tool catalog to categories permitted for the current workspace context."""
    has_doc = bool(request.filename or request.attachments or request.available_documents)
    catalog = dict(SCOPED_TOOL_CATALOG)
    if (request.search_type or "").lower() == "closed":
        catalog.pop("web.tavily.search", None)
    if (request.search_type or "").lower() == "open":
        for k in ("rag.local.search", "rag.graph.synthesize", "doc.full.read", "doc.ats.score"):
            catalog.pop(k, None)
    if not has_doc:
        catalog.pop("doc.ats.score", None)
    return catalog


def _validate_tool_categories(cats: List[str]) -> List[str]:
    return [c for c in cats if c in SCOPED_TOOL_CATALOG]


def _safe_intent(val: str, fallback: IntentClass) -> IntentClass:
    low = (val or "").strip().lower()
    for ic in IntentClass:
        if ic.value == low:
            return ic
    return fallback


def _safe_scope(val: str, intent: IntentClass) -> RetrievalScope:
    low = (val or "").strip().lower()
    for sc in RetrievalScope:
        if sc.value == low:
            return sc
    return INTENT_TO_DEFAULT_SCOPE.get(intent.value, RetrievalScope.NONE)


def _build_deterministic_dag_fallback(
    request: PipelineRequest,
    stage0: Stage0Result,
    stage2: Stage2Result,
) -> Stage3Result:
    """
    Zero-LLM fallback DAG builder when Stage 3 LLM call is unavailable or fails.
    Preserves multi-label parallel steps and ambiguous-document clarification gate.
    """
    t0 = time.perf_counter()
    query = stage0.cleaned_query or request.question

    if "ambiguous_target_document" in stage2.escalation_reasons and len(request.available_documents) > 1:
        doc_list = ", ".join(request.available_documents[:5])
        dag = ExecutionDAG(
            resolved_query=query,
            clarify_user=True,
            clarification_question=f"Which document would you like me to check? Available files: {doc_list}.",
            scoped_tools=[],
            steps=[],
        )
        clarify_dims = (
            stage2.dimensions.model_copy()
            if stage2.dimensions is not None
            else default_dimensions_for_intent(IntentClass.CLARIFY_USER, RetrievalScope.NONE)
        )
        clarify_dims.ambiguity_policy = AmbiguityPolicy.CLARIFY_FIRST
        return Stage3Result(
            used=True,
            dag=dag,
            primary_intent=IntentClass.CLARIFY_USER,
            model_tier=ModelTier.FAST_WORKHORSE,
            reasoning_effort=ReasoningEffort.LOW,
            dimensions=clarify_dims,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    active = [i for i in stage2.active_capabilities if i in ALL_CAPABILITY_INTENTS] or [stage2.top_intent.value]
    steps: List[DAGStep] = []
    scoped: List[str] = []

    intent_tool_map = {
        "direct": "llm.direct.respond",
        "creative_chat": "llm.creative.brainstorm",
        "local_rag": "rag.local.search",
        "graph_rag": "rag.graph.synthesize",
        "web_search": "web.tavily.search",
        "code_agent": "code.agent.generate",
        "deep_research": "research.deep.synthesize",
    }

    for idx, cap in enumerate(active[:3], 1):
        ic = IntentClass(cap)
        default_sc = INTENT_TO_DEFAULT_SCOPE.get(cap, RetrievalScope.NONE)
        if cap == "deep_research" and stage2.retrieval_scope == RetrievalScope.LIVE_WEB:
            default_sc = RetrievalScope.LIVE_WEB
        sc = stage2.retrieval_scope if idx == 1 else default_sc
        tool = intent_tool_map.get(cap, "llm.direct.respond")
        if tool not in scoped:
            scoped.append(tool)
        steps.append(
            DAGStep(
                id=f"s{idx}",
                intent=ic,
                retrieval_scope=sc,
                query=query,
                tool_categories=[tool],
                depends_on=[],
            )
        )

    if len(steps) > 1:
        root_ids = [s.id for s in steps]
        steps.append(
            DAGStep(
                id=f"s{len(steps) + 1}",
                intent=IntentClass.DEEP_RESEARCH if stage2.model_tier == ModelTier.DEEP_REASONING else stage2.top_intent,
                retrieval_scope=RetrievalScope.NONE,
                query=f"Synthesize retrieved evidence to answer: {query}",
                tool_categories=["research.deep.synthesize"],
                depends_on=root_ids,
            )
        )
        if "research.deep.synthesize" not in scoped:
            scoped.append("research.deep.synthesize")

    dag = ExecutionDAG(
        resolved_query=query,
        clarify_user=False,
        scoped_tools=scoped,
        steps=steps,
    )
    fallback_dims = (
        stage2.dimensions.model_copy()
        if stage2.dimensions is not None
        else default_dimensions_for_intent(stage2.top_intent, stage2.retrieval_scope)
    )
    return Stage3Result(
        used=True,
        dag=dag,
        primary_intent=stage2.top_intent,
        model_tier=stage2.model_tier,
        reasoning_effort=stage2.reasoning_effort,
        dimensions=fallback_dims,
        latency_ms=(time.perf_counter() - t0) * 1000.0,
    )


def evaluate_stage3(
    request: PipelineRequest,
    stage0: Stage0Result,
    stage2: Stage2Result,
    llm_caller: Optional[Callable[..., str]] = None,
) -> Stage3Result:
    """
    Run Stage 3 Conversation-Aware Small-LLM Planner & DAG Decomposer.
    Falls back cleanly to deterministic multi-label DAG if LLM is unavailable.
    """
    t0 = time.perf_counter()
    query = stage0.cleaned_query or request.question
    recent_turns = _trim_recent_turns(request.conversation_context, max_turns=5)
    scoped_catalog = _scoped_catalog_for_request(request)

    if llm_caller is None:
        try:
            from ..rag.hybrid import _call_unified_llm
            from ..services.groq_service import groq_service

            def _groq_first_planner_caller(
                *,
                system_prompt: str,
                user_prompt: str,
                temperature: float = 0.0,
                max_tokens: int = 300,
                model: Optional[str] = None,
            ) -> str:
                if groq_service.is_configured():
                    groq_out = groq_service.call_groq_small(
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        timeout=4.5,
                        json_mode=True,
                    )
                    if groq_out:
                        return groq_out
                return _call_unified_llm(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    model=model,
                )

            llm_caller = _groq_first_planner_caller
        except Exception:
            return _build_deterministic_dag_fallback(request, stage0, stage2)

    planner_model = (
        Config.STAGE3_PLANNER_MODEL
        or model_service.resolve_background_model()
    )

    workspace_meta = {
        "attached_file": request.filename or "None",
        "available_documents": request.available_documents[:10],
        "search_mode": request.search_type,
        "requires_vision": stage0.requires_vision,
        "code_sandbox": stage0.code_sandbox,
        "stage2_candidates": stage2.active_capabilities,
        "stage2_dimensions": stage2.dimensions.model_dump(mode="json") if stage2.dimensions else None,
        "escalation_reasons": stage2.escalation_reasons,
    }

    prompt = f"""You are Stage 3 of a 4-tier Intent Planner & DAG Decomposer.
Analyze the user's message, short-term conversation turns, and workspace metadata, then return ONLY strict JSON matching the schema below.

Workspace Metadata:
{json.dumps(workspace_meta, indent=2)}

Permitted Scoped Tool Categories (pick only relevant categories):
{json.dumps(scoped_catalog, indent=2)}

Recent Conversation Turns (last 3-5 turns):
{recent_turns}

Current User Message:
"{query}"

YOUR FOUR JOBS:
1. Coreference & Follow-Up Resolution: Rewrite ambiguous pronouns ("it", "that clause", "their pricing") into a self-contained `resolved_query`.
2. Compound Multi-Intent Decomposition: Split multi-part queries into `steps` forming a DAG. Independent steps have `depends_on: []` (executed concurrently); final synthesis step has `depends_on: ["s1", "s2"]`.
3. Clarification Gate: Set `clarify_user: true` ONLY if the request is genuinely ambiguous and missing a mandatory parameter (e.g. multiple files exist and user asks "compare the files" without naming which, or underspecified action). Otherwise `clarify_user: false`.
4. Scoped Tool Pre-Filtering: Populate `scoped_tools` with only the 1-4 needed tool category IDs from the permitted list. For fresh live-web queries that do not reference prior session files, keep `retrieval_scope` as `live_web` and omit `rag.local.search`.

Valid intents: {ALL_CAPABILITY_INTENTS + ["clarify_user"]}
Valid retrieval_scope: ["none", "local_fact_rag", "full_document", "global_synthesis_graphrag", "live_web", "hybrid_rag_web"]
Valid model_tier: ["fast_workhorse", "balanced_flagship", "deep_reasoning"]
Valid reasoning_effort: ["low", "medium", "high"]
Valid cognitive_goal: {ALL_COGNITIVE_GOALS}
Valid knowledge_source: {ALL_KNOWLEDGE_SOURCES}
Valid grounding_policy: {ALL_GROUNDING_POLICIES}
Valid reasoning_mode: {ALL_REASONING_MODES}
Valid ambiguity_policy: {ALL_AMBIGUITY_POLICIES}
Valid persona_posture: {ALL_PERSONA_POSTURES}
Valid output_style: {ALL_OUTPUT_STYLES}

Return ONLY valid JSON (use arrays for multi-select dimensions whenever >=1 value applies):
{{
  "resolved_query": "self-contained query",
  "primary_intent": "one of valid intents",
  "model_tier": "fast_workhorse|balanced_flagship|deep_reasoning",
  "reasoning_effort": "low|medium|high",
  "cognitive_goal": "one of valid cognitive_goal",
  "secondary_goals": [],
  "knowledge_sources": ["one or more valid knowledge_source"],
  "grounding_policies": ["one or more valid grounding_policy"],
  "reasoning_modes": ["one or more valid reasoning_mode"],
  "ambiguity_policy": "one of valid ambiguity_policy",
  "persona_postures": ["one or more valid persona_posture"],
  "output_styles": ["one or more valid output_style"],
  "artifact_format": null,
  "clarify_user": false,
  "clarification_question": null,
  "scoped_tools": ["rag.local.search"],
  "steps": [
    {{
      "id": "s1",
      "intent": "local_rag",
      "retrieval_scope": "local_fact_rag",
      "query": "specific sub-query",
      "tool_categories": ["rag.local.search"],
      "depends_on": []
    }}
  ]
}}"""

    try:
        raw = llm_caller(
            system_prompt=(
                "You are a deterministic JSON Schema query planner. "
                "Output ONLY valid JSON with no markdown fences or commentary."
            ),
            user_prompt=prompt,
            temperature=0.0,
            max_tokens=450,
            model=planner_model,
        )
        cleaned_raw = raw.replace("```json", "").replace("```", "").strip()
        parsed_dict = json.loads(cleaned_raw)
        payload = _PlannerResponsePayload.model_validate(parsed_dict)

        primary_intent = _safe_intent(payload.primary_intent, stage2.top_intent)
        if payload.clarify_user:
            primary_intent = IntentClass.CLARIFY_USER

        try:
            model_tier = ModelTier(payload.model_tier.lower())
        except ValueError:
            model_tier = stage2.model_tier

        if stage0.model_tier_override is not None:
            model_tier = stage0.model_tier_override

        try:
            effort = ReasoningEffort(payload.reasoning_effort.lower())
        except ValueError:
            effort = stage2.reasoning_effort

        dag_steps: List[DAGStep] = []
        for idx, s in enumerate(payload.steps[:5], 1):
            st_intent = _safe_intent(s.intent, primary_intent)
            st_scope = _safe_scope(s.retrieval_scope, st_intent)
            if stage0.large_doc_rag and st_scope == RetrievalScope.FULL_DOCUMENT:
                st_scope = RetrievalScope.LOCAL_FACT_RAG
            if stage0.force_closed and st_scope == RetrievalScope.LIVE_WEB:
                st_scope = RetrievalScope.LOCAL_FACT_RAG
            dag_steps.append(
                DAGStep(
                    id=s.id or f"s{idx}",
                    intent=st_intent,
                    retrieval_scope=st_scope,
                    query=(s.query or payload.resolved_query or query).strip(),
                    tool_categories=_validate_tool_categories(s.tool_categories),
                    depends_on=list(s.depends_on or []),
                )
            )

        dag = ExecutionDAG(
            resolved_query=(payload.resolved_query or query).strip(),
            clarify_user=bool(payload.clarify_user),
            clarification_question=payload.clarification_question,
            scoped_tools=_validate_tool_categories(payload.scoped_tools),
            steps=dag_steps,
        )

        base_dims = (
            stage2.dimensions.model_copy()
            if stage2.dimensions is not None
            else default_dimensions_for_intent(primary_intent, stage2.retrieval_scope)
        )
        p_goal = _safe_enum(CognitiveGoal, payload.cognitive_goal, base_dims.cognitive_goal)
        sec_goals = [
            g for g in _safe_enum_list(CognitiveGoal, payload.secondary_goals, p_goal) if g != p_goal
        ] or base_dims.secondary_goals
        k_srcs = _safe_enum_list(
            KnowledgeSource,
            payload.knowledge_sources or ([payload.knowledge_source] if payload.knowledge_source else []),
            _safe_enum(KnowledgeSource, payload.knowledge_source, base_dims.knowledge_source),
        )
        g_pols = _safe_enum_list(
            GroundingPolicy,
            payload.grounding_policies or ([payload.grounding_policy] if payload.grounding_policy else []),
            _safe_enum(GroundingPolicy, payload.grounding_policy, base_dims.grounding_policy),
        )
        r_mods = _safe_enum_list(
            ReasoningMode,
            payload.reasoning_modes or ([payload.reasoning_mode] if payload.reasoning_mode else []),
            _safe_enum(ReasoningMode, payload.reasoning_mode, base_dims.reasoning_mode),
        )
        p_poss = _safe_enum_list(
            PersonaPosture,
            payload.persona_postures or ([payload.persona_posture] if payload.persona_posture else []),
            _safe_enum(PersonaPosture, payload.persona_posture, base_dims.persona_posture),
        )
        o_stys = _safe_enum_list(
            OutputStyle,
            payload.output_styles or ([payload.output_style] if payload.output_style else []),
            _safe_enum(OutputStyle, payload.output_style, base_dims.output_style),
        )
        art_fmt = (payload.artifact_format or base_dims.artifact_format or "").strip().lower() or None
        if art_fmt in ("pdf", "docx", "csv") and OutputStyle.INTERACTIVE_ARTIFACT not in o_stys:
            o_stys.append(OutputStyle.INTERACTIVE_ARTIFACT)

        dims = RoutingDimensions(
            cognitive_goal=p_goal,
            secondary_goals=sec_goals,
            knowledge_sources=k_srcs,
            grounding_policies=g_pols,
            reasoning_modes=r_mods,
            ambiguity_policy=(
                AmbiguityPolicy.CLARIFY_FIRST
                if payload.clarify_user
                else _safe_enum(AmbiguityPolicy, payload.ambiguity_policy, base_dims.ambiguity_policy)
            ),
            persona_postures=p_poss,
            output_styles=o_stys,
            artifact_format=art_fmt,
            target_pages=base_dims.target_pages,
            goal_probs=base_dims.goal_probs,
        )

        return Stage3Result(
            used=True,
            dag=dag,
            primary_intent=primary_intent,
            model_tier=model_tier,
            reasoning_effort=effort,
            dimensions=dims,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
    except Exception as exc:
        logger.warning("Stage 3 LLM planner failed (%s); using deterministic DAG fallback.", exc)
        fallback = _build_deterministic_dag_fallback(request, stage0, stage2)
        fallback.error = str(exc)
        fallback.latency_ms = (time.perf_counter() - t0) * 1000.0
        return fallback
