"""
Canonical 4-Tier Intent Taxonomy, Model Tiers, Retrieval Scopes, and Routing Schemas.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator


class IntentClass(str, Enum):
    DIRECT = "direct"
    CREATIVE_CHAT = "creative_chat"
    LOCAL_RAG = "local_rag"
    GRAPH_RAG = "graph_rag"
    WEB_SEARCH = "web_search"
    CODE_AGENT = "code_agent"
    DEEP_RESEARCH = "deep_research"
    CLARIFY_USER = "clarify_user"
    BLOCKED_SECURITY = "blocked_security"


class ModelTier(str, Enum):
    FAST_WORKHORSE = "fast_workhorse"
    BALANCED_FLAGSHIP = "balanced_flagship"
    DEEP_REASONING = "deep_reasoning"


class ReasoningEffort(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class RetrievalScope(str, Enum):
    NONE = "none"
    LOCAL_FACT_RAG = "local_fact_rag"
    FULL_DOCUMENT = "full_document"
    GLOBAL_SYNTHESIS_GRAPHRAG = "global_synthesis_graphrag"
    LIVE_WEB = "live_web"
    HYBRID_RAG_WEB = "hybrid_rag_web"


# ── 5-Dimensional Intent Identification Taxonomy ──────────────────────────────


class CognitiveGoal(str, Enum):
    """Dimension 1: What the user is actually trying to achieve."""
    CASUAL_SOCIAL = "casual_social"
    FACT_LOOKUP = "fact_lookup"
    LEARN_CONCEPT = "learn_concept"
    DESIGN_ARCHITECTURE = "design_architecture"
    IMPLEMENT_GUIDANCE = "implement_guidance"
    IMPLEMENT_CODE = "implement_code"
    DEBUG_TROUBLESHOOT = "debug_troubleshoot"
    COMPARE_EVALUATE = "compare_evaluate"
    SUMMARIZE_DISTILL = "summarize_distill"
    SYNTHESIZE_RESEARCH = "synthesize_research"
    ANALYZE_DATA = "analyze_data"
    EXECUTE_ACTION = "execute_action"
    CREATIVE_DRAFT = "creative_draft"
    RECALL_MEMORY = "recall_memory"


class KnowledgeSource(str, Enum):
    """Dimension 2a: Primary knowledge backend required."""
    PARAMETRIC_PRIMARY = "parametric_primary"
    INTERNAL_RAG = "internal_rag"
    WORKSPACE_MEMORY = "workspace_memory"
    LIVE_WEB = "live_web"
    HYBRID_WEB_INTERNAL = "hybrid_web_internal"
    HYBRID_WEB_PARAMETRIC = "hybrid_web_parametric"


class GroundingPolicy(str, Enum):
    """Dimension 2b: How strictly the answer must bind to retrieved spans."""
    PARAMETRIC_ONLY = "parametric_only"
    WEB_OPTIONAL_VERIFY = "web_optional_verify"
    ENRICHMENT_BLEND = "enrichment_blend"
    STRICT_GROUNDING = "strict_grounding"
    MEMORY_GROUNDED = "memory_grounded"


class ReasoningMode(str, Enum):
    """Dimension 3a: Cognitive deliberation depth required."""
    FAST_DIRECT = "fast_direct"
    STRUCTURED_SYNTHESIS = "structured_synthesis"
    DEEP_REASONING = "deep_reasoning"
    PARALLEL_MAP_REDUCE = "parallel_map_reduce"


class AmbiguityPolicy(str, Enum):
    """Dimension 3b: How to resolve missing stack/target context."""
    ANSWER_DIRECTLY = "answer_directly"
    STATE_ASSUMPTIONS_AND_ANSWER = "state_assumptions_and_answer"
    CLARIFY_FIRST = "clarify_first"
    SCOPE_THEN_DEEPEN = "scope_then_deepen"


class PersonaPosture(str, Enum):
    """Dimension 4: Teaching voice and intellectual register."""
    WARM_COMPANION = "warm_companion"
    DIRECT_CONCISE = "direct_concise"
    SENIOR_ARCHITECT_MENTOR = "senior_architect_mentor"
    PEER_ENGINEER = "peer_engineer"
    SOCRATIC_TUTOR = "socratic_tutor"
    RESEARCH_ANALYST = "research_analyst"
    EXECUTIVE_BRIEF = "executive_brief"
    CREATIVE_PARTNER = "creative_partner"


class OutputStyle(str, Enum):
    """Dimension 5: Expected response structure and length calibration."""
    SHORT_DIRECT = "short_direct"
    CONVERSATIONAL_PROSE = "conversational_prose"
    STRUCTURED_BLUEPRINT = "structured_blueprint"
    COMPARISON_TABLE = "comparison_table"
    RUNNABLE_CODE = "runnable_code"
    EXECUTIVE_BRIEF = "executive_brief"
    STUDY_GUIDE_NOTES = "study_guide_notes"
    EVIDENCE_CITED_REPORT = "evidence_cited_report"
    INTERACTIVE_ARTIFACT = "interactive_artifact"


ALL_COGNITIVE_GOALS: List[str] = [e.value for e in CognitiveGoal]
ALL_KNOWLEDGE_SOURCES: List[str] = [e.value for e in KnowledgeSource]
ALL_GROUNDING_POLICIES: List[str] = [e.value for e in GroundingPolicy]
ALL_REASONING_MODES: List[str] = [e.value for e in ReasoningMode]
ALL_AMBIGUITY_POLICIES: List[str] = [e.value for e in AmbiguityPolicy]
ALL_PERSONA_POSTURES: List[str] = [e.value for e in PersonaPosture]
ALL_OUTPUT_STYLES: List[str] = [e.value for e in OutputStyle]


def _dedupe_preserve_order(items: List[Any]) -> List[Any]:
    seen = set()
    out: List[Any] = []
    for item in items:
        key = item.value if isinstance(item, Enum) else item
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


class RoutingDimensions(BaseModel):
    """Full 5-Dimensional multi-select intent evaluation passed across Stage 0 -> 1 -> 2 -> 3 -> Prompts."""
    model_config = ConfigDict(protected_namespaces=())

    # Dimension 1: Cognitive Goal (>= 1)
    cognitive_goal: CognitiveGoal = CognitiveGoal.FACT_LOOKUP
    secondary_goals: List[CognitiveGoal] = Field(default_factory=list)

    # Dimension 2: Knowledge Sources & Grounding Policies (>= 1 each)
    knowledge_source: KnowledgeSource = KnowledgeSource.PARAMETRIC_PRIMARY
    knowledge_sources: List[KnowledgeSource] = Field(default_factory=list)
    grounding_policy: GroundingPolicy = GroundingPolicy.PARAMETRIC_ONLY
    grounding_policies: List[GroundingPolicy] = Field(default_factory=list)

    # Dimension 3: Reasoning Modes & Ambiguity Policy (>= 1 each)
    reasoning_mode: ReasoningMode = ReasoningMode.FAST_DIRECT
    reasoning_modes: List[ReasoningMode] = Field(default_factory=list)
    ambiguity_policy: AmbiguityPolicy = AmbiguityPolicy.ANSWER_DIRECTLY

    # Dimension 4: Persona & Pedagogical Postures (>= 1)
    persona_posture: PersonaPosture = PersonaPosture.DIRECT_CONCISE
    persona_postures: List[PersonaPosture] = Field(default_factory=list)

    # Dimension 5: Expected Output Styles & Artifact Target (>= 1)
    output_style: OutputStyle = OutputStyle.SHORT_DIRECT
    output_styles: List[OutputStyle] = Field(default_factory=list)
    artifact_format: Optional[str] = None
    target_pages: Optional[int] = None

    goal_probs: Dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _sync_multidim_lists(self) -> "RoutingDimensions":
        fields_set = self.model_fields_set
        pairs = (
            ("knowledge_source", "knowledge_sources"),
            ("grounding_policy", "grounding_policies"),
            ("reasoning_mode", "reasoning_modes"),
            ("persona_posture", "persona_postures"),
            ("output_style", "output_styles"),
        )
        for single_attr, list_attr in pairs:
            lst = _dedupe_preserve_order(list(getattr(self, list_attr) or []))
            single_val = getattr(self, single_attr)
            if list_attr in fields_set and lst and single_attr not in fields_set:
                setattr(self, single_attr, lst[0])
                setattr(self, list_attr, lst)
            elif not lst:
                setattr(self, list_attr, [single_val])
            elif single_attr in fields_set and single_val not in lst:
                setattr(self, list_attr, _dedupe_preserve_order([single_val, *lst]))
            else:
                setattr(self, list_attr, lst)
        self.secondary_goals = _dedupe_preserve_order(
            [g for g in (self.secondary_goals or []) if g != self.cognitive_goal]
        )
        if self.artifact_format:
            fmt = str(self.artifact_format).strip().lower()
            self.artifact_format = fmt if fmt in ("pdf", "docx", "csv") else None
        return self

    def all_goals(self) -> List[CognitiveGoal]:
        return _dedupe_preserve_order([self.cognitive_goal, *(self.secondary_goals or [])])

    def resolved_knowledge_sources(self) -> List[KnowledgeSource]:
        return _dedupe_preserve_order(list(self.knowledge_sources or [self.knowledge_source]))

    def resolved_grounding_policies(self) -> List[GroundingPolicy]:
        return _dedupe_preserve_order(list(self.grounding_policies or [self.grounding_policy]))

    def resolved_reasoning_modes(self) -> List[ReasoningMode]:
        return _dedupe_preserve_order(list(self.reasoning_modes or [self.reasoning_mode]))

    def resolved_persona_postures(self) -> List[PersonaPosture]:
        return _dedupe_preserve_order(list(self.persona_postures or [self.persona_posture]))

    def resolved_output_styles(self) -> List[OutputStyle]:
        return _dedupe_preserve_order(list(self.output_styles or [self.output_style]))

    def missing_dimensions(self) -> List[str]:
        missing: List[str] = []
        if not self.cognitive_goal:
            missing.append("dim1_cognitive_goal")
        if not self.resolved_knowledge_sources() or not self.resolved_grounding_policies():
            missing.append("dim2_knowledge_source")
        if not self.resolved_reasoning_modes() or not self.ambiguity_policy:
            missing.append("dim3_reasoning_mode")
        if not self.resolved_persona_postures():
            missing.append("dim4_persona_posture")
        if not self.resolved_output_styles():
            missing.append("dim5_output_style")
        return missing

    def all_dimensions_populated(self) -> bool:
        return len(self.missing_dimensions()) == 0


def default_dimensions_for_intent(
    intent: IntentClass,
    scope: RetrievalScope,
    sub_intent: Optional[str] = None,
) -> RoutingDimensions:
    """Derive coherent baseline 5D state from canonical intent, scope, and sub_intent."""
    sub = (sub_intent or "").strip().lower()
    if sub == "greeting":
        return RoutingDimensions(
            cognitive_goal=CognitiveGoal.CASUAL_SOCIAL,
            knowledge_source=KnowledgeSource.PARAMETRIC_PRIMARY,
            grounding_policy=GroundingPolicy.PARAMETRIC_ONLY,
            reasoning_mode=ReasoningMode.FAST_DIRECT,
            ambiguity_policy=AmbiguityPolicy.ANSWER_DIRECTLY,
            persona_posture=PersonaPosture.WARM_COMPANION,
            output_style=OutputStyle.CONVERSATIONAL_PROSE,
        )
    if sub == "ats_resume":
        return RoutingDimensions(
            cognitive_goal=CognitiveGoal.ANALYZE_DATA,
            knowledge_source=KnowledgeSource.INTERNAL_RAG,
            grounding_policy=GroundingPolicy.STRICT_GROUNDING,
            reasoning_mode=ReasoningMode.STRUCTURED_SYNTHESIS,
            ambiguity_policy=AmbiguityPolicy.ANSWER_DIRECTLY,
            persona_posture=PersonaPosture.EXECUTIVE_BRIEF,
            output_style=OutputStyle.INTERACTIVE_ARTIFACT,
        )
    if sub == "generate_notes":
        return RoutingDimensions(
            cognitive_goal=CognitiveGoal.SUMMARIZE_DISTILL,
            knowledge_source=KnowledgeSource.INTERNAL_RAG,
            grounding_policy=GroundingPolicy.STRICT_GROUNDING,
            reasoning_mode=ReasoningMode.STRUCTURED_SYNTHESIS,
            ambiguity_policy=AmbiguityPolicy.ANSWER_DIRECTLY,
            persona_posture=PersonaPosture.SOCRATIC_TUTOR,
            output_style=OutputStyle.STUDY_GUIDE_NOTES,
        )
    if sub == "summarize":
        return RoutingDimensions(
            cognitive_goal=CognitiveGoal.SUMMARIZE_DISTILL,
            knowledge_source=KnowledgeSource.INTERNAL_RAG,
            grounding_policy=GroundingPolicy.STRICT_GROUNDING,
            reasoning_mode=ReasoningMode.STRUCTURED_SYNTHESIS,
            ambiguity_policy=AmbiguityPolicy.ANSWER_DIRECTLY,
            persona_posture=PersonaPosture.EXECUTIVE_BRIEF,
            output_style=OutputStyle.EXECUTIVE_BRIEF,
        )
    if intent == IntentClass.CREATIVE_CHAT:
        return RoutingDimensions(
            cognitive_goal=CognitiveGoal.CREATIVE_DRAFT,
            knowledge_source=KnowledgeSource.PARAMETRIC_PRIMARY,
            grounding_policy=GroundingPolicy.PARAMETRIC_ONLY,
            reasoning_mode=ReasoningMode.STRUCTURED_SYNTHESIS,
            ambiguity_policy=AmbiguityPolicy.ANSWER_DIRECTLY,
            persona_posture=PersonaPosture.CREATIVE_PARTNER,
            output_style=OutputStyle.CONVERSATIONAL_PROSE,
        )
    if intent == IntentClass.CODE_AGENT:
        return RoutingDimensions(
            cognitive_goal=CognitiveGoal.IMPLEMENT_CODE,
            knowledge_source=KnowledgeSource.INTERNAL_RAG if scope != RetrievalScope.NONE else KnowledgeSource.PARAMETRIC_PRIMARY,
            grounding_policy=GroundingPolicy.STRICT_GROUNDING if scope != RetrievalScope.NONE else GroundingPolicy.PARAMETRIC_ONLY,
            reasoning_mode=ReasoningMode.STRUCTURED_SYNTHESIS,
            ambiguity_policy=AmbiguityPolicy.STATE_ASSUMPTIONS_AND_ANSWER,
            persona_posture=PersonaPosture.PEER_ENGINEER,
            output_style=OutputStyle.RUNNABLE_CODE,
        )
    if intent == IntentClass.LOCAL_RAG:
        return RoutingDimensions(
            cognitive_goal=CognitiveGoal.FACT_LOOKUP,
            knowledge_source=KnowledgeSource.HYBRID_WEB_INTERNAL if scope == RetrievalScope.HYBRID_RAG_WEB else KnowledgeSource.INTERNAL_RAG,
            grounding_policy=GroundingPolicy.STRICT_GROUNDING,
            reasoning_mode=ReasoningMode.STRUCTURED_SYNTHESIS,
            ambiguity_policy=AmbiguityPolicy.ANSWER_DIRECTLY,
            persona_posture=PersonaPosture.RESEARCH_ANALYST,
            output_style=OutputStyle.EVIDENCE_CITED_REPORT,
        )
    if intent == IntentClass.GRAPH_RAG:
        return RoutingDimensions(
            cognitive_goal=CognitiveGoal.COMPARE_EVALUATE,
            secondary_goals=[CognitiveGoal.SYNTHESIZE_RESEARCH],
            knowledge_source=KnowledgeSource.INTERNAL_RAG,
            grounding_policy=GroundingPolicy.STRICT_GROUNDING,
            reasoning_mode=ReasoningMode.DEEP_REASONING,
            ambiguity_policy=AmbiguityPolicy.ANSWER_DIRECTLY,
            persona_posture=PersonaPosture.RESEARCH_ANALYST,
            output_style=OutputStyle.COMPARISON_TABLE,
        )
    if intent == IntentClass.WEB_SEARCH:
        return RoutingDimensions(
            cognitive_goal=CognitiveGoal.FACT_LOOKUP,
            knowledge_source=KnowledgeSource.LIVE_WEB,
            grounding_policy=GroundingPolicy.ENRICHMENT_BLEND,
            reasoning_mode=ReasoningMode.FAST_DIRECT,
            ambiguity_policy=AmbiguityPolicy.ANSWER_DIRECTLY,
            persona_posture=PersonaPosture.RESEARCH_ANALYST,
            output_style=OutputStyle.SHORT_DIRECT,
        )
    if intent == IntentClass.DEEP_RESEARCH:
        return RoutingDimensions(
            cognitive_goal=CognitiveGoal.SYNTHESIZE_RESEARCH,
            secondary_goals=[CognitiveGoal.COMPARE_EVALUATE],
            knowledge_source=KnowledgeSource.HYBRID_WEB_INTERNAL if scope == RetrievalScope.HYBRID_RAG_WEB else KnowledgeSource.LIVE_WEB,
            grounding_policy=GroundingPolicy.ENRICHMENT_BLEND,
            reasoning_mode=ReasoningMode.DEEP_REASONING,
            ambiguity_policy=AmbiguityPolicy.STATE_ASSUMPTIONS_AND_ANSWER,
            persona_posture=PersonaPosture.RESEARCH_ANALYST,
            output_style=OutputStyle.EVIDENCE_CITED_REPORT,
        )
    if intent == IntentClass.CLARIFY_USER:
        return RoutingDimensions(
            cognitive_goal=CognitiveGoal.FACT_LOOKUP,
            knowledge_source=KnowledgeSource.INTERNAL_RAG if scope != RetrievalScope.NONE else KnowledgeSource.PARAMETRIC_PRIMARY,
            grounding_policy=GroundingPolicy.PARAMETRIC_ONLY,
            reasoning_mode=ReasoningMode.FAST_DIRECT,
            ambiguity_policy=AmbiguityPolicy.CLARIFY_FIRST,
            persona_posture=PersonaPosture.DIRECT_CONCISE,
            output_style=OutputStyle.SHORT_DIRECT,
        )
    return RoutingDimensions()


ALL_CAPABILITY_INTENTS: List[str] = [
    IntentClass.DIRECT.value,
    IntentClass.CREATIVE_CHAT.value,
    IntentClass.LOCAL_RAG.value,
    IntentClass.GRAPH_RAG.value,
    IntentClass.WEB_SEARCH.value,
    IntentClass.CODE_AGENT.value,
    IntentClass.DEEP_RESEARCH.value,
]


INTENT_TO_DEFAULT_TIER: Dict[str, ModelTier] = {
    IntentClass.DIRECT.value: ModelTier.FAST_WORKHORSE,
    IntentClass.CREATIVE_CHAT.value: ModelTier.BALANCED_FLAGSHIP,
    IntentClass.LOCAL_RAG.value: ModelTier.BALANCED_FLAGSHIP,
    IntentClass.GRAPH_RAG.value: ModelTier.DEEP_REASONING,
    IntentClass.WEB_SEARCH.value: ModelTier.BALANCED_FLAGSHIP,
    IntentClass.CODE_AGENT.value: ModelTier.BALANCED_FLAGSHIP,
    IntentClass.DEEP_RESEARCH.value: ModelTier.DEEP_REASONING,
    IntentClass.CLARIFY_USER.value: ModelTier.FAST_WORKHORSE,
    IntentClass.BLOCKED_SECURITY.value: ModelTier.FAST_WORKHORSE,
}


INTENT_TO_DEFAULT_EFFORT: Dict[str, ReasoningEffort] = {
    IntentClass.DIRECT.value: ReasoningEffort.LOW,
    IntentClass.CREATIVE_CHAT.value: ReasoningEffort.MEDIUM,
    IntentClass.LOCAL_RAG.value: ReasoningEffort.MEDIUM,
    IntentClass.GRAPH_RAG.value: ReasoningEffort.HIGH,
    IntentClass.WEB_SEARCH.value: ReasoningEffort.MEDIUM,
    IntentClass.CODE_AGENT.value: ReasoningEffort.MEDIUM,
    IntentClass.DEEP_RESEARCH.value: ReasoningEffort.HIGH,
    IntentClass.CLARIFY_USER.value: ReasoningEffort.LOW,
    IntentClass.BLOCKED_SECURITY.value: ReasoningEffort.LOW,
}


INTENT_TO_DEFAULT_SCOPE: Dict[str, RetrievalScope] = {
    IntentClass.DIRECT.value: RetrievalScope.NONE,
    IntentClass.CREATIVE_CHAT.value: RetrievalScope.NONE,
    IntentClass.LOCAL_RAG.value: RetrievalScope.LOCAL_FACT_RAG,
    IntentClass.GRAPH_RAG.value: RetrievalScope.GLOBAL_SYNTHESIS_GRAPHRAG,
    IntentClass.WEB_SEARCH.value: RetrievalScope.LIVE_WEB,
    IntentClass.CODE_AGENT.value: RetrievalScope.NONE,
    IntentClass.DEEP_RESEARCH.value: RetrievalScope.HYBRID_RAG_WEB,
    IntentClass.CLARIFY_USER.value: RetrievalScope.NONE,
    IntentClass.BLOCKED_SECURITY.value: RetrievalScope.NONE,
}


SCOPED_TOOL_CATALOG: Dict[str, str] = {
    "llm.direct.respond": "Direct conversational, greeting, recall, or identity response with no retrieval.",
    "llm.creative.brainstorm": "Creative writing, brainstorming, hypotheticals, and capability exploration.",
    "rag.local.search": "Hybrid vector + BM25 search over user's uploaded documents.",
    "rag.graph.synthesize": "Multi-hop entity/concept graph traversal and cross-section synthesis over documents.",
    "doc.full.read": "Full-document read for summarization, notes, or exhaustive overview.",
    "doc.ats.score": "Structured ATS resume scoring and section-by-section critique.",
    "web.tavily.search": "Live real-time web search for current facts, news, quotes, and post-cutoff data.",
    "code.agent.generate": "Code generation, debugging, refactoring, SQL, and algorithm design.",
    "code.sandbox.analyze": "Tabular data (CSV/Excel) analysis and code sandbox execution.",
    "research.deep.synthesize": "Multi-step deep research combining document/web evidence and reasoning.",
    "memory.conversations.search": "Search past non-incognito conversations by lexical FTS + semantic vector similarity.",
    "memory.recent.list": "List recent non-incognito conversation summaries and titles.",
    "memory.facts.search": "Bi-temporal personal memory lookup across pgvector, exact KV, and Neo4j user graph.",
    "memory.diary.update": "Explicitly update a pinned Memory Diary block when user asks to remember/forget a rule.",
}


class AttachmentInfo(BaseModel):
    filename: str
    mime_type: Optional[str] = None
    size_bytes: Optional[int] = None
    page_count: Optional[int] = None
    chunk_count: Optional[int] = None


class PipelineRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    question: str
    user_id: Optional[str] = None
    search_type: str = "hybrid"  # "hybrid" | "closed" | "open"
    filename: Optional[str] = None
    conversation_context: Optional[str] = None
    requested_model: Optional[str] = None
    model_pin: Optional[str] = None
    web_search_force: Optional[str] = None  # "force" | "auto" | "off"
    deep_research: bool = False
    incognito: bool = False
    attachments: List[AttachmentInfo] = Field(default_factory=list)
    available_documents: List[str] = Field(default_factory=list)


class DAGStep(BaseModel):
    id: str
    intent: IntentClass
    retrieval_scope: RetrievalScope = RetrievalScope.NONE
    query: str
    tool_categories: List[str] = Field(default_factory=list)
    depends_on: List[str] = Field(default_factory=list)


class ExecutionDAG(BaseModel):
    steps: List[DAGStep] = Field(default_factory=list)
    resolved_query: str = ""
    clarify_user: bool = False
    clarification_question: Optional[str] = None
    scoped_tools: List[str] = Field(default_factory=list)


class Stage0Result(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    blocked: bool = False
    block_reason: Optional[str] = None
    safety_score: float = 0.0
    finalized: bool = False
    intent: Optional[IntentClass] = None
    sub_intent: Optional[str] = None
    retrieval_scope: Optional[RetrievalScope] = None
    model_tier_override: Optional[ModelTier] = None
    model_pin_resolved: Optional[str] = None
    requires_vision: bool = False
    code_sandbox: bool = False
    large_doc_rag: bool = False
    incognito: bool = False
    force_web: bool = False
    force_closed: bool = False
    force_deep_research: bool = False
    slash_command: Optional[str] = None
    entity_patterns: List[str] = Field(default_factory=list)
    cleaned_query: str = ""
    adversarial_detected: bool = False
    dimensions: Optional[RoutingDimensions] = None
    latency_ms: float = 0.0


class Stage1Result(BaseModel):
    route_name: Optional[str] = None
    calibrated_prob: float = 0.0
    second_prob: float = 0.0
    margin: float = 0.0
    all_probs: Dict[str, float] = Field(default_factory=dict)
    dimension_probs: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    comparison_scores: Dict[str, float] = Field(default_factory=dict)
    dimensions: Optional[RoutingDimensions] = None
    single_clause: bool = True
    has_unresolved_pronoun: bool = False
    early_exit: bool = False
    backend_used: str = "unknown"
    latency_ms: float = 0.0


class Stage2Result(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    capability_probs: Dict[str, float] = Field(default_factory=dict)
    active_capabilities: List[str] = Field(default_factory=list)
    top_intent: IntentClass = IntentClass.DIRECT
    top_confidence: float = 0.0
    model_tier: ModelTier = ModelTier.BALANCED_FLAGSHIP
    reasoning_effort: ReasoningEffort = ReasoningEffort.MEDIUM
    temporal_freshness_prob: float = 0.0
    requires_fresh_web: bool = False
    retrieval_scope: RetrievalScope = RetrievalScope.NONE
    safety_risk_prob: float = 0.0
    is_safe: bool = True
    needs_stage3_escalation: bool = False
    escalation_reasons: List[str] = Field(default_factory=list)
    dimensions: Optional[RoutingDimensions] = None
    backend_used: str = "calibrated_surrogate"
    latency_ms: float = 0.0


class Stage3Result(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    used: bool = False
    dag: Optional[ExecutionDAG] = None
    primary_intent: Optional[IntentClass] = None
    model_tier: Optional[ModelTier] = None
    reasoning_effort: Optional[ReasoningEffort] = None
    dimensions: Optional[RoutingDimensions] = None
    latency_ms: float = 0.0
    error: Optional[str] = None


class RoutingDecision(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    intent: IntentClass
    sub_intent: Optional[str] = None
    active_intents: List[IntentClass] = Field(default_factory=list)
    retrieval_scope: RetrievalScope
    model_tier: ModelTier
    reasoning_effort: ReasoningEffort
    resolved_model: str
    rewritten_query: str
    confidence: float
    exit_stage: int  # 0, 1, 2, or 3
    blocked: bool = False
    block_reason: Optional[str] = None
    clarify_user: bool = False
    clarification_question: Optional[str] = None
    incognito: bool = False
    requires_vision: bool = False
    code_sandbox: bool = False
    requires_fresh_web: bool = False
    dimensions: RoutingDimensions = Field(default_factory=RoutingDimensions)
    scoped_tools: List[str] = Field(default_factory=list)
    dag: ExecutionDAG = Field(default_factory=ExecutionDAG)
    stage_latencies_ms: Dict[str, float] = Field(default_factory=dict)
    total_latency_ms: float = 0.0
    stage0: Optional[Stage0Result] = None
    stage1: Optional[Stage1Result] = None
    stage2: Optional[Stage2Result] = None
    stage3: Optional[Stage3Result] = None

    def to_telemetry_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent.value,
            "sub_intent": self.sub_intent,
            "active_intents": [i.value for i in self.active_intents],
            "retrieval_scope": self.retrieval_scope.value,
            "model_tier": self.model_tier.value,
            "reasoning_effort": self.reasoning_effort.value,
            "resolved_model": self.resolved_model,
            "exit_stage": self.exit_stage,
            "confidence": round(self.confidence, 4),
            "blocked": self.blocked,
            "clarify_user": self.clarify_user,
            "incognito": self.incognito,
            "requires_vision": self.requires_vision,
            "code_sandbox": self.code_sandbox,
            "dimensions": self.dimensions.model_dump(mode="json"),
            "scoped_tools": self.scoped_tools,
            "dag_steps": [s.model_dump() for s in self.dag.steps],
            "stage_latencies_ms": {k: round(v, 3) for k, v in self.stage_latencies_ms.items()},
            "total_latency_ms": round(self.total_latency_ms, 3),
        }
