"""
Canonical 4-Tier Intent Taxonomy, Model Tiers, Retrieval Scopes, and Routing Schemas.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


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
    latency_ms: float = 0.0


class Stage1Result(BaseModel):
    route_name: Optional[str] = None
    calibrated_prob: float = 0.0
    second_prob: float = 0.0
    margin: float = 0.0
    all_probs: Dict[str, float] = Field(default_factory=dict)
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
    backend_used: str = "calibrated_surrogate"
    latency_ms: float = 0.0


class Stage3Result(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    used: bool = False
    dag: Optional[ExecutionDAG] = None
    primary_intent: Optional[IntentClass] = None
    model_tier: Optional[ModelTier] = None
    reasoning_effort: Optional[ReasoningEffort] = None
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
            "scoped_tools": self.scoped_tools,
            "dag_steps": [s.model_dump() for s in self.dag.steps],
            "stage_latencies_ms": {k: round(v, 3) for k, v in self.stage_latencies_ms.items()},
            "total_latency_ms": round(self.total_latency_ms, 3),
        }
