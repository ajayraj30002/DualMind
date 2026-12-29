"""
4-Tier Intent Classification & Routing Pipeline Orchestrator.

Coordinates:
  Stage 0 — Deterministic Fast-Path & Mandatory Pre-Routing Safety Gate (<2 ms)
  Stage 1 — Calibrated Embedding Semantic Router (10–25 ms, Local CPU)
  Stage 2 — Shared-Base Multi-LoRA ModernBERT Classifier (CPU ONNX / Optional ZeroGPU)
  Stage 3 — Conversation-Aware Small-LLM Planner & DAG Decomposer (150–300 ms)
"""
from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional

from ..services.model_service import model_service
from .stage0_gate import evaluate_stage0
from .stage1_semantic import get_stage1_router
from .stage2_modernbert import get_stage2_classifier
from .stage3_planner import evaluate_stage3
from .taxonomy import (
    INTENT_TO_DEFAULT_EFFORT,
    INTENT_TO_DEFAULT_SCOPE,
    INTENT_TO_DEFAULT_TIER,
    DAGStep,
    ExecutionDAG,
    IntentClass,
    ModelTier,
    PipelineRequest,
    ReasoningEffort,
    ReasoningMode,
    RetrievalScope,
    RoutingDecision,
    RoutingDimensions,
    default_dimensions_for_intent,
)

_INTENT_TO_TOOL: Dict[IntentClass, str] = {
    IntentClass.DIRECT: "llm.direct.respond",
    IntentClass.CREATIVE_CHAT: "llm.creative.brainstorm",
    IntentClass.LOCAL_RAG: "rag.local.search",
    IntentClass.GRAPH_RAG: "rag.graph.synthesize",
    IntentClass.WEB_SEARCH: "web.tavily.search",
    IntentClass.CODE_AGENT: "code.agent.generate",
    IntentClass.DEEP_RESEARCH: "research.deep.synthesize",
}


def _single_step_dag(
    intent: IntentClass,
    scope: RetrievalScope,
    query: str,
    sub_intent: Optional[str] = None,
    code_sandbox: bool = False,
) -> ExecutionDAG:
    tool = _INTENT_TO_TOOL.get(intent, "llm.direct.respond")
    if sub_intent == "ats_resume":
        tool = "doc.ats.score"
    elif scope == RetrievalScope.FULL_DOCUMENT:
        tool = "doc.full.read"
    elif code_sandbox and intent == IntentClass.CODE_AGENT:
        tool = "code.sandbox.analyze"

    return ExecutionDAG(
        resolved_query=query,
        clarify_user=False,
        scoped_tools=[tool],
        steps=[
            DAGStep(
                id="s1",
                intent=intent,
                retrieval_scope=scope,
                query=query,
                tool_categories=[tool],
                depends_on=[],
            )
        ],
    )


class IntentPipeline:
    """Unified entry point for DualMind's 4-tier intent classification pipeline."""

    def __init__(self, llm_caller: Optional[Callable[..., str]] = None) -> None:
        self.llm_caller = llm_caller

    def classify_and_plan(self, request: PipelineRequest) -> RoutingDecision:
        t_total = time.perf_counter()
        latencies: Dict[str, float] = {}

        # ── STAGE 0: Deterministic Fast-Path & Safety Gate ──────────────────────
        s0 = evaluate_stage0(request)
        latencies["stage0"] = s0.latency_ms

        if s0.blocked:
            resolved_model = model_service.resolve_tier_model(
                model_tier=ModelTier.FAST_WORKHORSE.value,
                requested_model=request.requested_model,
                model_pin=request.model_pin,
                requires_vision=False,
            )
            return RoutingDecision(
                intent=IntentClass.BLOCKED_SECURITY,
                active_intents=[IntentClass.BLOCKED_SECURITY],
                retrieval_scope=RetrievalScope.NONE,
                model_tier=ModelTier.FAST_WORKHORSE,
                reasoning_effort=ReasoningEffort.LOW,
                resolved_model=resolved_model,
                rewritten_query=s0.cleaned_query or request.question,
                confidence=s0.safety_score,
                exit_stage=0,
                blocked=True,
                block_reason=s0.block_reason,
                incognito=s0.incognito,
                dag=ExecutionDAG(resolved_query=s0.cleaned_query or request.question),
                stage_latencies_ms=latencies,
                total_latency_ms=(time.perf_counter() - t_total) * 1000.0,
                stage0=s0,
            )

        if s0.finalized and s0.intent is not None:
            intent = s0.intent
            scope = s0.retrieval_scope or INTENT_TO_DEFAULT_SCOPE.get(intent.value, RetrievalScope.NONE)
            tier = s0.model_tier_override or INTENT_TO_DEFAULT_TIER.get(intent.value, ModelTier.BALANCED_FLAGSHIP)
            effort = INTENT_TO_DEFAULT_EFFORT.get(intent.value, ReasoningEffort.MEDIUM)
            if tier == ModelTier.DEEP_REASONING:
                effort = ReasoningEffort.HIGH
            elif tier == ModelTier.FAST_WORKHORSE:
                effort = ReasoningEffort.LOW

            query = s0.cleaned_query or request.question
            dag = _single_step_dag(intent, scope, query, sub_intent=s0.sub_intent, code_sandbox=s0.code_sandbox)
            resolved_model = model_service.resolve_tier_model(
                model_tier=tier.value,
                requested_model=request.requested_model,
                model_pin=request.model_pin,
                requires_vision=s0.requires_vision,
            )
            return RoutingDecision(
                intent=intent,
                sub_intent=s0.sub_intent,
                active_intents=[intent],
                retrieval_scope=scope,
                model_tier=tier,
                reasoning_effort=effort,
                resolved_model=resolved_model,
                rewritten_query=query,
                confidence=1.0,
                exit_stage=0,
                incognito=s0.incognito,
                requires_vision=s0.requires_vision,
                code_sandbox=s0.code_sandbox,
                requires_fresh_web=(scope in (RetrievalScope.LIVE_WEB, RetrievalScope.HYBRID_RAG_WEB)),
                dimensions=s0.dimensions or default_dimensions_for_intent(intent, scope, sub_intent=s0.sub_intent),
                scoped_tools=dag.scoped_tools,
                dag=dag,
                stage_latencies_ms=latencies,
                total_latency_ms=(time.perf_counter() - t_total) * 1000.0,
                stage0=s0,
            )

        # ── STAGE 1: Calibrated Embedding Semantic Router ───────────────────────
        s1 = get_stage1_router().evaluate(request, s0)
        latencies["stage1"] = s1.latency_ms

        s1_dims = s1.dimensions or default_dimensions_for_intent(
            IntentClass(s1.route_name) if s1.route_name else IntentClass.DIRECT,
            RetrievalScope.NONE,
        )
        if s1.early_exit and s1.route_name is not None and s1_dims.all_dimensions_populated():
            intent = IntentClass(s1.route_name)
            scope = INTENT_TO_DEFAULT_SCOPE.get(intent.value, RetrievalScope.NONE)
            if s0.large_doc_rag and scope == RetrievalScope.FULL_DOCUMENT:
                scope = RetrievalScope.LOCAL_FACT_RAG
            tier = s0.model_tier_override or INTENT_TO_DEFAULT_TIER.get(intent.value, ModelTier.BALANCED_FLAGSHIP)
            effort = INTENT_TO_DEFAULT_EFFORT.get(intent.value, ReasoningEffort.MEDIUM)
            dims_rmodes = s1_dims.resolved_reasoning_modes()
            if tier == ModelTier.DEEP_REASONING or any(
                rm in (ReasoningMode.DEEP_REASONING, ReasoningMode.PARALLEL_MAP_REDUCE) for rm in dims_rmodes
            ):
                effort = ReasoningEffort.HIGH
            elif ReasoningMode.STRUCTURED_SYNTHESIS in dims_rmodes and effort == ReasoningEffort.LOW:
                effort = ReasoningEffort.MEDIUM

            query = s0.cleaned_query or request.question
            dag = _single_step_dag(intent, scope, query, code_sandbox=s0.code_sandbox)
            resolved_model = model_service.resolve_tier_model(
                model_tier=tier.value,
                requested_model=request.requested_model,
                model_pin=request.model_pin,
                requires_vision=s0.requires_vision,
            )
            return RoutingDecision(
                intent=intent,
                active_intents=[intent],
                retrieval_scope=scope,
                model_tier=tier,
                reasoning_effort=effort,
                resolved_model=resolved_model,
                rewritten_query=query,
                confidence=s1.calibrated_prob,
                exit_stage=1,
                incognito=s0.incognito,
                requires_vision=s0.requires_vision,
                code_sandbox=s0.code_sandbox,
                requires_fresh_web=(intent in (IntentClass.WEB_SEARCH, IntentClass.DEEP_RESEARCH)),
                dimensions=s1.dimensions or default_dimensions_for_intent(intent, scope),
                scoped_tools=dag.scoped_tools,
                dag=dag,
                stage_latencies_ms=latencies,
                total_latency_ms=(time.perf_counter() - t_total) * 1000.0,
                stage0=s0,
                stage1=s1,
            )

        # ── STAGE 2: Shared-Base Multi-LoRA ModernBERT Classifier ─────────────────
        s2 = get_stage2_classifier().evaluate(request, s0, s1)
        latencies["stage2"] = s2.latency_ms

        if not s2.is_safe:
            resolved_model = model_service.resolve_tier_model(
                model_tier=ModelTier.FAST_WORKHORSE.value,
                requested_model=request.requested_model,
                model_pin=request.model_pin,
                requires_vision=False,
            )
            return RoutingDecision(
                intent=IntentClass.BLOCKED_SECURITY,
                active_intents=[IntentClass.BLOCKED_SECURITY],
                retrieval_scope=RetrievalScope.NONE,
                model_tier=ModelTier.FAST_WORKHORSE,
                reasoning_effort=ReasoningEffort.LOW,
                resolved_model=resolved_model,
                rewritten_query=s0.cleaned_query or request.question,
                confidence=s2.safety_risk_prob,
                exit_stage=2,
                blocked=True,
                block_reason="Stage 2 safety head flagged high jailbreak/policy violation risk.",
                incognito=s0.incognito,
                dag=ExecutionDAG(resolved_query=s0.cleaned_query or request.question),
                stage_latencies_ms=latencies,
                total_latency_ms=(time.perf_counter() - t_total) * 1000.0,
                stage0=s0,
                stage1=s1,
                stage2=s2,
            )

        if not s2.needs_stage3_escalation:
            query = s0.cleaned_query or request.question
            active_intents = [IntentClass(c) for c in s2.active_capabilities]
            dag = _single_step_dag(s2.top_intent, s2.retrieval_scope, query, code_sandbox=s0.code_sandbox)
            resolved_model = model_service.resolve_tier_model(
                model_tier=s2.model_tier.value,
                requested_model=request.requested_model,
                model_pin=request.model_pin,
                requires_vision=s0.requires_vision,
            )
            return RoutingDecision(
                intent=s2.top_intent,
                active_intents=active_intents,
                retrieval_scope=s2.retrieval_scope,
                model_tier=s2.model_tier,
                reasoning_effort=s2.reasoning_effort,
                resolved_model=resolved_model,
                rewritten_query=query,
                confidence=s2.top_confidence,
                exit_stage=2,
                incognito=s0.incognito,
                requires_vision=s0.requires_vision,
                code_sandbox=s0.code_sandbox,
                requires_fresh_web=s2.requires_fresh_web,
                dimensions=s2.dimensions or default_dimensions_for_intent(s2.top_intent, s2.retrieval_scope),
                scoped_tools=dag.scoped_tools,
                dag=dag,
                stage_latencies_ms=latencies,
                total_latency_ms=(time.perf_counter() - t_total) * 1000.0,
                stage0=s0,
                stage1=s1,
                stage2=s2,
            )

        # ── STAGE 3: Conversation-Aware Small-LLM Planner & DAG Decomposer ──────
        s3 = evaluate_stage3(request, s0, s2, llm_caller=self.llm_caller)
        latencies["stage3"] = s3.latency_ms

        dag = s3.dag or _single_step_dag(
            s2.top_intent, s2.retrieval_scope, s0.cleaned_query or request.question, code_sandbox=s0.code_sandbox
        )
        final_intent = s3.primary_intent or s2.top_intent
        if dag.clarify_user:
            final_intent = IntentClass.CLARIFY_USER

        final_dims = s3.dimensions or s2.dimensions or default_dimensions_for_intent(final_intent, final_scope)
        final_tier = s0.model_tier_override or s3.model_tier or s2.model_tier
        final_effort = s3.reasoning_effort or s2.reasoning_effort
        final_rmodes = final_dims.resolved_reasoning_modes()
        if final_tier == ModelTier.DEEP_REASONING or any(
            rm in (ReasoningMode.DEEP_REASONING, ReasoningMode.PARALLEL_MAP_REDUCE) for rm in final_rmodes
        ):
            final_effort = ReasoningEffort.HIGH
        elif ReasoningMode.STRUCTURED_SYNTHESIS in final_rmodes and final_effort == ReasoningEffort.LOW:
            final_effort = ReasoningEffort.MEDIUM

        step_scopes = [st.retrieval_scope for st in dag.steps if st.retrieval_scope != RetrievalScope.NONE]
        if len(set(step_scopes)) > 1:
            final_scope = RetrievalScope.HYBRID_RAG_WEB
        elif step_scopes:
            final_scope = step_scopes[0]
        else:
            final_scope = s2.retrieval_scope if not dag.clarify_user else RetrievalScope.NONE

        active_intents: List[IntentClass] = []
        for st in dag.steps:
            if st.intent not in active_intents:
                active_intents.append(st.intent)
        if not active_intents:
            active_intents = [final_intent]

        resolved_model = model_service.resolve_tier_model(
            model_tier=final_tier.value,
            requested_model=request.requested_model,
            model_pin=request.model_pin,
            requires_vision=s0.requires_vision,
        )

        return RoutingDecision(
            intent=final_intent,
            active_intents=active_intents,
            retrieval_scope=final_scope,
            model_tier=final_tier,
            reasoning_effort=final_effort,
            resolved_model=resolved_model,
            rewritten_query=dag.resolved_query or s0.cleaned_query or request.question,
            confidence=s2.top_confidence,
            exit_stage=3,
            clarify_user=dag.clarify_user,
            clarification_question=dag.clarification_question,
            incognito=s0.incognito,
            requires_vision=s0.requires_vision,
            code_sandbox=s0.code_sandbox,
            requires_fresh_web=s2.requires_fresh_web or (final_scope in (RetrievalScope.LIVE_WEB, RetrievalScope.HYBRID_RAG_WEB)),
            dimensions=s3.dimensions or s2.dimensions or default_dimensions_for_intent(final_intent, final_scope),
            scoped_tools=dag.scoped_tools,
            dag=dag,
            stage_latencies_ms=latencies,
            total_latency_ms=(time.perf_counter() - t_total) * 1000.0,
            stage0=s0,
            stage1=s1,
            stage2=s2,
            stage3=s3,
        )


_default_pipeline = IntentPipeline()


def classify_and_plan(request: PipelineRequest) -> RoutingDecision:
    """Module-level convenience wrapper using the default IntentPipeline."""
    return _default_pipeline.classify_and_plan(request)
