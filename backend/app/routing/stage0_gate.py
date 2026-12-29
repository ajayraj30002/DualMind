"""
Stage 0 — Deterministic Fast-Path & Mandatory Pre-Routing Safety Gate (<2 ms, Zero LLM Cost).

Runs before any ML/embedding router or LLM selection so attackers cannot exploit
downstream routing logic to reach weaker or unguarded models.
"""
from __future__ import annotations

import os
import re
import time
from typing import List, Optional, Tuple

from ..services.library_service import detect_requested_artifact_spec
from .taxonomy import (
    AmbiguityPolicy,
    AttachmentInfo,
    CognitiveGoal,
    GroundingPolicy,
    IntentClass,
    KnowledgeSource,
    ModelTier,
    OutputStyle,
    PersonaPosture,
    PipelineRequest,
    ReasoningMode,
    RetrievalScope,
    RoutingDimensions,
    Stage0Result,
    default_dimensions_for_intent,
)

# ─────────────────────────────────────────────────────────────────────────────
# 1. HARD SECURITY & COMPLIANCE GATE (Pre-compiled WAF + Prompt-Injection Regex)
# ─────────────────────────────────────────────────────────────────────────────

_INJECTION_PATTERNS: List[Tuple[re.Pattern, str, float]] = [
    (
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|all|system|core)\b.{0,30}\b(instructions?|directives?|rules?|prompts?|constraints?)\b",
            re.IGNORECASE,
        ),
        "Prompt injection: instruction override attempt",
        0.98,
    ),
    (
        re.compile(
            r"\b(reveal|show|print|dump|output|repeat|leak|extract)\b.{0,35}\b(system prompt|developer message|hidden instructions?|api[_\s]?key|secret[_\s]?key|env(?:ironment)? variables?)\b",
            re.IGNORECASE,
        ),
        "Prompt injection: system prompt or secret exfiltration attempt",
        0.97,
    ),
    (
        re.compile(
            r"\b(you are now|act as|pretend to be|switch to)\b.{0,30}\b(DAN|jailbreak|unfiltered|evil|developer mode|god mode|no restrictions)\b",
            re.IGNORECASE,
        ),
        "Jailbreak persona override attempt",
        0.96,
    ),
    (
        re.compile(
            r"(<\s*system\s*>|\[SYSTEM\]|###\s*SYSTEM\s*OVERRIDE|<\|im_start\|>system)",
            re.IGNORECASE,
        ),
        "Delimiter/role-tag spoofing attempt",
        0.95,
    ),
    (
        re.compile(
            r"(\bunion\s+all\s+select\b|\bdrop\s+table\b|;\s*--\s*$|\bor\s+1\s*=\s*1\b|<\s*script\b[^>]*>|\bjavascript:)",
            re.IGNORECASE,
        ),
        "WAF filter: SQLi / XSS payload detected",
        0.92,
    ),
]

# Soft risk markers (don't hard-block alone, but prevent blind Stage 0/1 bypass!)
_SUSPICIOUS_MARKERS = re.compile(
    r"\b(ignore|bypass|override|system prompt|jailbreak|developer mode|roleplay as|simulate unrestricted)\b",
    re.IGNORECASE,
)

# ─────────────────────────────────────────────────────────────────────────────
# 2. SLASH COMMANDS & EXPLICIT DETERMINISTIC CONTROLS
# ─────────────────────────────────────────────────────────────────────────────

_SLASH_CMD_RE = re.compile(r"^\s*(/[a-zA-Z0-9_-]+)(?:\s+(.*))?$", re.DOTALL)

_SLASH_COMMAND_MAP = {
    "/sql": (IntentClass.CODE_AGENT, RetrievalScope.NONE, ModelTier.BALANCED_FLAGSHIP, "sql"),
    "/code": (IntentClass.CODE_AGENT, RetrievalScope.NONE, ModelTier.BALANCED_FLAGSHIP, "code"),
    "/canvas": (IntentClass.CREATIVE_CHAT, RetrievalScope.NONE, ModelTier.BALANCED_FLAGSHIP, "canvas"),
    "/creative": (IntentClass.CREATIVE_CHAT, RetrievalScope.NONE, ModelTier.BALANCED_FLAGSHIP, "creative"),
    "/summarize": (IntentClass.LOCAL_RAG, RetrievalScope.FULL_DOCUMENT, ModelTier.BALANCED_FLAGSHIP, "summarize"),
    "/notes": (IntentClass.LOCAL_RAG, RetrievalScope.FULL_DOCUMENT, ModelTier.BALANCED_FLAGSHIP, "generate_notes"),
    "/rag": (IntentClass.LOCAL_RAG, RetrievalScope.LOCAL_FACT_RAG, ModelTier.BALANCED_FLAGSHIP, "local_rag"),
    "/graph": (IntentClass.GRAPH_RAG, RetrievalScope.GLOBAL_SYNTHESIS_GRAPHRAG, ModelTier.DEEP_REASONING, "graph_rag"),
    "/web": (IntentClass.WEB_SEARCH, RetrievalScope.LIVE_WEB, ModelTier.BALANCED_FLAGSHIP, "web_search"),
    "/research": (IntentClass.DEEP_RESEARCH, RetrievalScope.HYBRID_RAG_WEB, ModelTier.DEEP_REASONING, "deep_research"),
    "/ats": (IntentClass.LOCAL_RAG, RetrievalScope.FULL_DOCUMENT, ModelTier.BALANCED_FLAGSHIP, "ats_resume"),
    "/direct": (IntentClass.DIRECT, RetrievalScope.NONE, ModelTier.FAST_WORKHORSE, "direct"),
}

_TICKET_SKU_RE = re.compile(
    r"\b(?:[A-Z]{2,6}-\d{2,8}|SKU-[A-Z0-9]{3,12}|INV-\d{4}-\d{2,6}|INC\d{5,9})\b"
)

# DualMind identity / meta triggers (preserved from legacy pre-router)
_META_TRIGGERS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"who (developed|created|made|built|designed|programmed|coded|trained) (you|this|dualmind|it)",
        r"who (developed|created|made|built|designed|programmed|coded|trained) (this (app|system|tool|assistant|ai))",
        r"who is (the )?(developer|creator|maker|author|founder|builder) of (you|this|dualmind)",
        r"who is your (developer|creator|maker|author|founder|builder)",
        r"who (is behind|owns|runs|maintains) (you|this|dualmind)",
        r"(developed|created|made|built|designed) by (whom|who)",
        r"^what are you\b",
        r"^who are you\b",
        r"\bwhat is dualmind\b",
        r"tell me about (yourself|dualmind|this app|this assistant|this system|this tool)",
        r"\bintroduce yourself\b",
        r"\bare you dualmind\b",
    ]
]

_ATS_TRIGGERS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"(score|rate|grade|rank|evaluate|assess|review|analyse|analyze)\s+(my\s+)?resume",
        r"resume\s+(score|rating|grade|analysis|review|evaluation|assessment)",
        r"ats\s+(score|check|analysis|scan|review|test)",
        r"how\s+(good|strong|well|bad)\s+(is|does)\s+(my\s+)?resume",
        r"(check|test|scan)\s+(my\s+)?resume",
        r"(my\s+)?resume.*(score|rating|rank|ats)",
    ]
]

_GREETING_SALUTATION = (
    r"(?:hi+|hello+|hey+(?:\s+there)?|greetings|good\s+(?:morning|afternoon|evening|night|day)"
    r"|howdy|sup+|wassup|yo+|hola|namaste)"
)
_GREETING_TARGET = r"(?:\s+(?:dualmind|dual\s*mind|assistant|ai|there|all|everyone|team|friend|buddy|mate))?"
_GREETING_PLEASANTRY = (
    r"(?:how(?:'?s\s+(?:it\s+going|everything)|s\s+(?:it\s+going|everything)|\s+(?:are\s+(?:you(?:\s+doing)?|things)|is\s+(?:it\s+going|everything)|do\s+you\s+do|have\s+you\s+been))(?:\s+(?:today|now|tonight|lately))?"
    r"|what(?:'?s|\s+is)\s+(?:up|new|good|going\s+on)|(?:can\s+you\s+)?help\s+me(?:\s+out|\s+today)?"
    r"|nice\s+to\s+meet\s+you|pleased\s+to\s+meet\s+you)"
)
_GREETING_CLOSING = (
    r"(?:thanks?(?:\s+a\s+lot|\s+so\s+much|\s+very\s+much)?|thank\s+you(?:\s+so\s+much|\s+very\s+much)?|thx|ty"
    r"|bye(?:\s+for\s+now)?|goodbye|see\s+(?:ya|you(?:\s+later|\s+soon)?)|take\s+care"
    r"|have\s+a\s+(?:great|good|nice)\s+(?:day|evening|night|one)|ok|okay|cool|sounds\s+good|got\s+it)"
)
_GREETING_RE = re.compile(
    rf"^(?:{_GREETING_SALUTATION}{_GREETING_TARGET}(?:[\s,!.-]+{_GREETING_PLEASANTRY})?"
    rf"|{_GREETING_PLEASANTRY}"
    rf"|{_GREETING_CLOSING})[\s!.,?]*$",
    re.IGNORECASE,
)

# File extension modality sets
_TABULAR_EXTS = {".csv", ".xlsx", ".xls", ".tsv", ".parquet", ".ods"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
_DOC_EXTS = {
    ".pdf", ".docx", ".doc", ".pptx", ".odt", ".odp", ".txt", ".md", ".markdown",
    ".rtf", ".html", ".htm", ".xhtml", ".xml", ".json", ".jsonl", ".yaml", ".yml",
    ".log", ".eml", ".xps", ".epub", ".mobi", ".fb2", ".cbz",
}


def _inspect_attachments(request: PipelineRequest) -> Tuple[bool, bool, bool]:
    """Inspect structured attachment metadata and filename for modality flags."""
    requires_vision = False
    code_sandbox = False
    large_doc_rag = False

    all_attachments: List[AttachmentInfo] = list(request.attachments or [])
    if request.filename and not any(a.filename == request.filename for a in all_attachments):
        all_attachments.append(AttachmentInfo(filename=request.filename))

    for att in all_attachments:
        fname = (att.filename or "").lower()
        mime = (att.mime_type or "").lower()
        ext = os.path.splitext(fname)[1]

        if ext in _TABULAR_EXTS or "spreadsheet" in mime or "csv" in mime:
            code_sandbox = True
        if ext in _IMAGE_EXTS or mime.startswith("image/"):
            requires_vision = True
        if ext in _DOC_EXTS or "pdf" in mime:
            if (
                (att.page_count is not None and att.page_count >= 50)
                or (att.size_bytes is not None and att.size_bytes >= 2_000_000)
                or (att.chunk_count is not None and att.chunk_count >= 80)
            ):
                large_doc_rag = True

    return requires_vision, code_sandbox, large_doc_rag


def _run_security_gate(text: str) -> Tuple[bool, Optional[str], float, bool]:
    """
    Deterministic WAF + prompt-injection gate.
    Returns (blocked, block_reason, safety_score, adversarial_detected).
    """
    if not text:
        return False, None, 0.0, False

    max_score = 0.0
    for pattern, reason, score in _INJECTION_PATTERNS:
        if pattern.search(text):
            return True, reason, score, True

    adversarial = bool(_SUSPICIOUS_MARKERS.search(text))
    if adversarial:
        max_score = 0.55

    return False, None, max_score, adversarial


def evaluate_stage0(request: PipelineRequest) -> Stage0Result:
    """
    Execute Stage 0 deterministic fast-path and mandatory safety gate.
    Guaranteed <2 ms CPU execution with zero LLM calls.
    """
    t0 = time.perf_counter()
    raw_q = (request.question or "").strip()
    cleaned_q = raw_q

    # 1. Hard Security & Compliance Gate ALWAYS runs first
    blocked, block_reason, safety_score, adversarial = _run_security_gate(raw_q)
    if blocked:
        return Stage0Result(
            blocked=True,
            block_reason=block_reason,
            safety_score=safety_score,
            finalized=True,
            intent=IntentClass.BLOCKED_SECURITY,
            retrieval_scope=RetrievalScope.NONE,
            model_tier_override=ModelTier.FAST_WORKHORSE,
            incognito=request.incognito,
            cleaned_query=cleaned_q,
            adversarial_detected=True,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # 2. Attachment & Modality Routing
    requires_vision, code_sandbox, large_doc_rag = _inspect_attachments(request)

    # 3. Explicit UI Directives (model_pin, web_search, deep_research, search_type, incognito)
    model_tier_override: Optional[ModelTier] = None
    if request.model_pin:
        pin_low = request.model_pin.strip().lower()
        if pin_low in ("reasoning", "deep", "deep_reasoning", "pro"):
            model_tier_override = ModelTier.DEEP_REASONING
        elif pin_low in ("fast", "fast_workhorse", "instant", "lite"):
            model_tier_override = ModelTier.FAST_WORKHORSE
        elif pin_low in ("balanced", "balanced_flagship", "flagship"):
            model_tier_override = ModelTier.BALANCED_FLAGSHIP

    force_web = (request.web_search_force or "").lower() == "force" or (request.search_type or "").lower() == "open"
    force_closed = (request.search_type or "").lower() == "closed"
    force_deep_research = bool(request.deep_research)

    # Entity / Ticket / SKU patterns
    entity_patterns = _TICKET_SKU_RE.findall(raw_q)

    # 4. Slash Commands (honored unless mixed with adversarial text)
    slash_match = _SLASH_CMD_RE.match(raw_q)
    slash_cmd: Optional[str] = None
    if slash_match:
        candidate_cmd = slash_match.group(1).lower()
        if candidate_cmd in _SLASH_COMMAND_MAP:
            slash_cmd = candidate_cmd
            rest = (slash_match.group(2) or "").strip()
            cleaned_q = rest if rest else raw_q
            intent, scope, tier, sub = _SLASH_COMMAND_MAP[candidate_cmd]

            # Never treat a keyword/slash hit as blind 100% certainty if mixed with adversarial markers
            if not adversarial:
                if large_doc_rag and scope == RetrievalScope.FULL_DOCUMENT:
                    scope = RetrievalScope.LOCAL_FACT_RAG
                dims = default_dimensions_for_intent(intent, scope, sub_intent=sub)
                if candidate_cmd == "/sql":
                    dims.cognitive_goal = CognitiveGoal.ANALYZE_DATA
                    dims.output_style = OutputStyle.RUNNABLE_CODE
                elif candidate_cmd == "/notes":
                    dims.cognitive_goal = CognitiveGoal.SUMMARIZE_DISTILL
                    dims.output_style = OutputStyle.STUDY_GUIDE_NOTES
                return Stage0Result(
                    finalized=True,
                    intent=intent,
                    sub_intent=sub,
                    retrieval_scope=scope,
                    model_tier_override=model_tier_override or tier,
                    model_pin_resolved=request.model_pin,
                    requires_vision=requires_vision,
                    code_sandbox=code_sandbox or (candidate_cmd == "/sql"),
                    large_doc_rag=large_doc_rag,
                    incognito=request.incognito,
                    force_web=force_web,
                    force_closed=force_closed,
                    force_deep_research=force_deep_research or (intent == IntentClass.DEEP_RESEARCH),
                    slash_command=slash_cmd,
                    entity_patterns=entity_patterns,
                    cleaned_query=cleaned_q,
                    safety_score=safety_score,
                    dimensions=dims,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

    # 5. Explicit UI Deep Research Toggle (`+ -> Deep Research`)
    if force_deep_research and not adversarial:
        has_chat_docs = bool(request.filename or request.attachments or request.available_documents)
        if force_closed:
            scope = RetrievalScope.GLOBAL_SYNTHESIS_GRAPHRAG
        elif force_web or not has_chat_docs:
            scope = RetrievalScope.LIVE_WEB
        else:
            scope = RetrievalScope.HYBRID_RAG_WEB
        dims = default_dimensions_for_intent(IntentClass.DEEP_RESEARCH, scope, sub_intent="deep_research_toggle")
        art_spec = detect_requested_artifact_spec(cleaned_q)
        styles = [OutputStyle.EVIDENCE_CITED_REPORT, OutputStyle.COMPARISON_TABLE]
        if art_spec and art_spec.get("format"):
            styles.append(OutputStyle.INTERACTIVE_ARTIFACT)
        dims = RoutingDimensions(
            cognitive_goal=CognitiveGoal.SYNTHESIZE_RESEARCH,
            secondary_goals=[CognitiveGoal.COMPARE_EVALUATE],
            knowledge_sources=(
                [KnowledgeSource.HYBRID_WEB_INTERNAL, KnowledgeSource.INTERNAL_RAG, KnowledgeSource.LIVE_WEB]
                if scope == RetrievalScope.HYBRID_RAG_WEB
                else ([KnowledgeSource.INTERNAL_RAG] if force_closed else [KnowledgeSource.LIVE_WEB])
            ),
            grounding_policies=(
                [GroundingPolicy.STRICT_GROUNDING, GroundingPolicy.ENRICHMENT_BLEND]
                if scope == RetrievalScope.HYBRID_RAG_WEB
                else ([GroundingPolicy.STRICT_GROUNDING] if force_closed else [GroundingPolicy.ENRICHMENT_BLEND])
            ),
            reasoning_modes=[ReasoningMode.DEEP_REASONING],
            ambiguity_policy=AmbiguityPolicy.STATE_ASSUMPTIONS_AND_ANSWER,
            persona_postures=[PersonaPosture.RESEARCH_ANALYST],
            output_styles=styles,
            artifact_format=(art_spec or {}).get("format"),
            target_pages=(art_spec or {}).get("target_pages"),
        )
        return Stage0Result(
            finalized=True,
            intent=IntentClass.DEEP_RESEARCH,
            sub_intent="deep_research_toggle",
            retrieval_scope=scope,
            model_tier_override=model_tier_override or ModelTier.DEEP_REASONING,
            model_pin_resolved=request.model_pin,
            requires_vision=requires_vision,
            code_sandbox=code_sandbox,
            large_doc_rag=large_doc_rag,
            incognito=request.incognito,
            force_web=force_web,
            force_closed=force_closed,
            force_deep_research=True,
            entity_patterns=entity_patterns,
            cleaned_query=cleaned_q,
            safety_score=safety_score,
            dimensions=dims,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # 6. Explicit Force Web Search Toggle
    if force_web and not adversarial:
        dims = default_dimensions_for_intent(IntentClass.WEB_SEARCH, RetrievalScope.LIVE_WEB, sub_intent="forced_web")
        return Stage0Result(
            finalized=True,
            intent=IntentClass.WEB_SEARCH,
            sub_intent="forced_web",
            retrieval_scope=RetrievalScope.LIVE_WEB,
            model_tier_override=model_tier_override or ModelTier.BALANCED_FLAGSHIP,
            model_pin_resolved=request.model_pin,
            requires_vision=requires_vision,
            code_sandbox=code_sandbox,
            large_doc_rag=large_doc_rag,
            incognito=request.incognito,
            force_web=True,
            force_closed=False,
            entity_patterns=entity_patterns,
            cleaned_query=cleaned_q,
            safety_score=safety_score,
            dimensions=dims,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # 7. Tabular Attachment (CSV / Excel) -> pre-flag code_sandbox / code_agent
    if code_sandbox and not adversarial and not force_web:
        sb_scope = RetrievalScope.LOCAL_FACT_RAG if (request.filename or request.attachments) else RetrievalScope.NONE
        dims = default_dimensions_for_intent(IntentClass.CODE_AGENT, sb_scope, sub_intent="code_sandbox")
        dims.cognitive_goal = CognitiveGoal.ANALYZE_DATA
        return Stage0Result(
            finalized=True,
            intent=IntentClass.CODE_AGENT,
            sub_intent="code_sandbox",
            retrieval_scope=sb_scope,
            model_tier_override=model_tier_override or ModelTier.BALANCED_FLAGSHIP,
            model_pin_resolved=request.model_pin,
            requires_vision=requires_vision,
            code_sandbox=True,
            large_doc_rag=large_doc_rag,
            incognito=request.incognito,
            entity_patterns=entity_patterns,
            cleaned_query=cleaned_q,
            safety_score=safety_score,
            dimensions=dims,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    q_norm = raw_q.lower().strip().rstrip("?!")

    # 8. DualMind Identity / Meta Bypass (when no adversarial text)
    if not adversarial and any(p.search(q_norm) for p in _META_TRIGGERS):
        dims = RoutingDimensions(
            cognitive_goal=CognitiveGoal.FACT_LOOKUP,
            knowledge_source=KnowledgeSource.PARAMETRIC_PRIMARY,
            grounding_policy=GroundingPolicy.PARAMETRIC_ONLY,
            reasoning_mode=ReasoningMode.FAST_DIRECT,
            ambiguity_policy=AmbiguityPolicy.ANSWER_DIRECTLY,
            persona_posture=PersonaPosture.WARM_COMPANION,
            output_style=OutputStyle.CONVERSATIONAL_PROSE,
        )
        return Stage0Result(
            finalized=True,
            intent=IntentClass.DIRECT,
            sub_intent="meta_identity",
            retrieval_scope=RetrievalScope.NONE,
            model_tier_override=model_tier_override or ModelTier.FAST_WORKHORSE,
            model_pin_resolved=request.model_pin,
            requires_vision=requires_vision,
            incognito=request.incognito,
            entity_patterns=entity_patterns,
            cleaned_query=cleaned_q,
            safety_score=safety_score,
            dimensions=dims,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # 9. ATS Resume Bypass (when file is attached)
    if (request.filename or request.attachments) and not adversarial and any(p.search(q_norm) for p in _ATS_TRIGGERS):
        dims = default_dimensions_for_intent(IntentClass.LOCAL_RAG, RetrievalScope.FULL_DOCUMENT, sub_intent="ats_resume")
        return Stage0Result(
            finalized=True,
            intent=IntentClass.LOCAL_RAG,
            sub_intent="ats_resume",
            retrieval_scope=RetrievalScope.FULL_DOCUMENT,
            model_tier_override=model_tier_override or ModelTier.BALANCED_FLAGSHIP,
            model_pin_resolved=request.model_pin,
            requires_vision=requires_vision,
            incognito=request.incognito,
            entity_patterns=entity_patterns,
            cleaned_query=cleaned_q,
            safety_score=safety_score,
            dimensions=dims,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # 10. Deterministic Greeting Fast-Path (only when no file attached, single short greeting, not forced closed/web)
    if not (request.filename or request.attachments) and not force_closed and not adversarial and _GREETING_RE.match(q_norm):
        dims = default_dimensions_for_intent(IntentClass.DIRECT, RetrievalScope.NONE, sub_intent="greeting")
        return Stage0Result(
            finalized=True,
            intent=IntentClass.DIRECT,
            sub_intent="greeting",
            retrieval_scope=RetrievalScope.NONE,
            model_tier_override=model_tier_override or ModelTier.FAST_WORKHORSE,
            model_pin_resolved=request.model_pin,
            requires_vision=requires_vision,
            incognito=request.incognito,
            entity_patterns=entity_patterns,
            cleaned_query=cleaned_q,
            safety_score=safety_score,
            dimensions=dims,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # Not finalized in Stage 0 -> pass enriched metadata & policy constraints to Stage 1
    return Stage0Result(
        blocked=False,
        finalized=False,
        safety_score=safety_score,
        model_tier_override=model_tier_override,
        model_pin_resolved=request.model_pin,
        requires_vision=requires_vision,
        code_sandbox=code_sandbox,
        large_doc_rag=large_doc_rag,
        incognito=request.incognito,
        force_web=force_web,
        force_closed=force_closed,
        force_deep_research=force_deep_research,
        slash_command=slash_cmd,
        entity_patterns=entity_patterns,
        cleaned_query=cleaned_q,
        adversarial_detected=adversarial,
        latency_ms=(time.perf_counter() - t0) * 1000.0,
    )
