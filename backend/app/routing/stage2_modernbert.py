"""
Stage 2 — Shared-Base Multi-LoRA ModernBERT Classifier (Hybrid CPU ONNX / Optional @spaces.GPU).

Implements a 5-head multi-task classifier over a single shared ModernBERT-base forward pass:
  Head 1: Multi-Label Capability Intent (7 canonical classes, simultaneous activation supported)
  Head 2: Query Complexity & Model Tier (fast_workhorse / balanced_flagship / deep_reasoning + effort)
  Head 3: Temporal Freshness Need (requires real-time post-cutoff web data)
  Head 4: Retrieval Scope & Granularity (none / local_fact_rag / full_document / global_synthesis_graphrag / live_web)
  Head 5: Safety, Off-Topic & Jailbreak Verification

Deployment Strategy for Hugging Face Spaces + ZeroGPU:
  1. ONNX CPU Runtime (`stage2_modernbert.onnx`): Default low-latency CPU inference (~35-95 ms)
     that preserves ZeroGPU daily quota and avoids GPU queue IPC latency.
  2. PyTorch Shared-Base + 5 PEFT LoRA / Task Heads: Used when PyTorch adapter weights exist;
     offloads to `@spaces.GPU` only when `STAGE2_USE_ZEROGPU=true`, else CPU `inference_mode()`.
  3. Calibrated 5-Head Surrogate Fallback: Active out-of-the-box before fine-tuned LoRA/ONNX
     weights are trained on production logs, seamlessly escalating borderline queries to Stage 3.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..config import Config
from ..services.library_service import detect_requested_artifact_spec
from .taxonomy import (
    ALL_AMBIGUITY_POLICIES,
    ALL_CAPABILITY_INTENTS,
    ALL_COGNITIVE_GOALS,
    ALL_GROUNDING_POLICIES,
    ALL_KNOWLEDGE_SOURCES,
    ALL_OUTPUT_STYLES,
    ALL_PERSONA_POSTURES,
    ALL_REASONING_MODES,
    INTENT_TO_DEFAULT_EFFORT,
    INTENT_TO_DEFAULT_SCOPE,
    INTENT_TO_DEFAULT_TIER,
    AmbiguityPolicy,
    CognitiveGoal,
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
    Stage1Result,
    Stage2Result,
    default_dimensions_for_intent,
)

logger = logging.getLogger(__name__)

_CONVERSATIONAL_CHITCHAT_RE = re.compile(
    r"^(?:(?:hi+|hello+|hey+(?:\s+there)?|greetings|good\s+(?:morning|afternoon|evening|night|day)|howdy|sup+|yo+)[\s,!.-]*)?"
    r"(?:how(?:'?s\s+(?:it\s+going|everything)|s\s+(?:it\s+going|everything)|\s+(?:are\s+(?:you(?:\s+doing)?|things)|is\s+(?:it\s+going|everything)|do\s+you\s+do|have\s+you\s+been))"
    r"|what(?:'?s|\s+is)\s+(?:up|new|good|going\s+on)|(?:can\s+you\s+)?help\s+me(?:\s+out)?|are\s+you\s+(?:there|ready|available|an\s+ai)"
    r"|who\s+are\s+you|nice\s+to\s+meet\s+you|thank\s+you|thanks|hii+|whats\s+up|hi\s+dualmind)"
    r"(?:\s+(?:today|tonight|right\s+now|now|dualmind|assistant|please))?[\s!.,?]*$",
    re.IGNORECASE,
)

# Lexical & structural signals for Head 2 / Head 3 / Head 4 / Head 5 surrogate & fusion
_TEMPORAL_FRESHNESS_RE = re.compile(
    r"\b(today|tonight|right now|currently|latest|newest|recent|breaking|live|this week|this month|this year|2025|2026|stock price|weather|exchange rate|score|standings|release notes|cve-)\b",
    re.IGNORECASE,
)

_GRAPH_SYNTHESIS_RE = re.compile(
    r"\b(compare|contrast|relationship|relationships|between|across all|across sections|connect|cascade|dependencies|contradictions|synthesize|themes|trace how|end-to-end|indirect|patterns across|versus|vs\.?)\b",
    re.IGNORECASE,
)

_DEEP_REASONING_RE = re.compile(
    r"\b(comprehensive|exhaustive|due diligence|tradeoffs|trade-offs|architecture|evaluate|benchmark|in-depth|deep dive|literature review|multi-region|root cause|strategy|modeling|research)\b",
    re.IGNORECASE,
)

_FULL_DOC_RE = re.compile(
    r"\b(summari[sz]e|summarise|summary|summaey|sumary|summry|overview|entire document|whole file|full text|generate notes|study notes|key takeaways|bullet points|whats this|what is this|"
    r"about\s+this\s+(?:doc|document|pdf|file)|explain\s+this\s+(?:doc|document|pdf|file)|what(?:'s|\s+is)\s+in\s+this\s+(?:doc|document|pdf|file))\b",
    re.IGNORECASE,
)

_CODE_SIGNAL_RE = re.compile(
    r"\b(python|javascript|typescript|rust|sql|postgres|fastapi|react|docker|regex|debug|refactor|function|algorithm|script|error|traceback|pandas|pytest|api endpoint|git|"
    r"nested\s+loop|for\s+loop|while\s+loop|pattern\s+of\s+numbers|star\s+pattern|pyramid\s+pattern|snake\s+pattern|"
    r"recursion|time\s+complexity|space\s+complexity|linked\s+list|binary\s+tree|hash\s*map|leetcode|dsa|"
    r"write\s+(?:a\s+)?(?:program|code)|coding\s+(?:problem|question|exercise|challenge|interview|task)|code\s+(?:for|to))\b",
    re.IGNORECASE,
)

_ELLIPTICAL_FOLLOWUP_RE = re.compile(
    r"^(?:now\s+(?:for|do|try|make|write|use|show|about|with)|what\s+about|how\s+about|"
    r"same\s+(?:for|with|using)|invert\s+it|optimize\s+it|simplify\s+it|modify\s+it|try\s+with|and\s+(?:for|now|with))\b",
    re.IGNORECASE,
)

_CREATIVE_SIGNAL_RE = re.compile(
    r"\b(brainstorm|story|poem|haiku|imagine|metaphor|tagline|names for|roleplay|creative|fiction|hook|icebreaker|fun)\b",
    re.IGNORECASE,
)

_LOCAL_RAG_SIGNAL_RE = re.compile(
    r"\b(pdf|document|uploaded|attached|file|contract|handbook|resume|syllabus|report|section|chapter|clause|page|according to)\b",
    re.IGNORECASE,
)

_SINGULAR_DOC_REF_RE = re.compile(
    r"\b(?:the|this|that)\s+(?:attached|uploaded)?\s*(?:document|file|pdf|contract|report|handbook|manual|policy|resume|cv)\b",
    re.IGNORECASE,
)

_CONCEPT_TEACH_RE = re.compile(
    r"\b(?:explain|teach|how\s+does|how\s+do|what\s+is|what\s+are|intuition|analogy|eli5|walk\s+me\s+through)\b",
    re.IGNORECASE,
)

_ARCHITECTURE_BLUEPRINT_RE = re.compile(
    r"\b(?:oidc|oauth(?:\s*2(?:\.0)?)?|openid\s+connect|saml(?:\s*2\.0)?|pkce|rbac|abac|sso|jwt|mfa|zero\s+trust|"
    r"system\s+design|rate\s+limit(?:ing)?|idempoten(?:cy|t)|webhook\s+pipeline|event[- ]driven|microservices?|"
    r"steps?\s+to\s+implement|how\s+to\s+implement|integration\s+steps?|implement\s+(?:it|this|auth|authentication|authorization|sso)\s+in)\b",
    re.IGNORECASE,
)

_DEBUG_SIGNAL_RE = re.compile(
    r"\b(?:debug|traceback|stack\s*trace|exception|not\s+working|failing|502|500|403|401|404|cors|deadlock|memory\s+leak|why\s+is\s+my)\b",
    re.IGNORECASE,
)

_MEMORY_RECALL_RE = re.compile(
    r"\b(?:what\s+did\s+we\s+(?:talk|discuss)|earlier\s+in\s+this\s+chat|remind\s+me|remember\s+(?:that|my)|forget\s+(?:that|my))\b",
    re.IGNORECASE,
)

_TIER_LABELS = [
    ModelTier.FAST_WORKHORSE.value,
    ModelTier.BALANCED_FLAGSHIP.value,
    ModelTier.DEEP_REASONING.value,
]

_SCOPE_LABELS = [
    RetrievalScope.NONE.value,
    RetrievalScope.LOCAL_FACT_RAG.value,
    RetrievalScope.FULL_DOCUMENT.value,
    RetrievalScope.GLOBAL_SYNTHESIS_GRAPHRAG.value,
    RetrievalScope.LIVE_WEB.value,
    RetrievalScope.HYBRID_RAG_WEB.value,
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


class MultiLoRAModernBERTPyTorch:
    """
    Shared ModernBERT-base backbone + 5 parallel task-specific heads / LoRA adapters.
    Designed to run on CPU or optional `@spaces.GPU` without loading 5 separate encoders.
    """

    def __init__(self, model_dir: Path) -> None:
        import torch
        import torch.nn as nn
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.base_model = AutoModel.from_pretrained(Config.STAGE2_BASE_MODEL)

        # Optionally wrap PEFT Multi-LoRA adapters if present (supports 5 legacy + 4 5D adapters)
        lora_dirs = {
            name: model_dir / f"lora_{name}"
            for name in (
                "intent", "complexity", "freshness", "scope", "safety",
                "goal", "source", "reasoning", "style",
            )
            if (model_dir / f"lora_{name}").exists()
        }
        self._has_peft_adapters = False
        if lora_dirs:
            from peft import PeftModel

            first_name, first_path = next(iter(lora_dirs.items()))
            self.base_model = PeftModel.from_pretrained(
                self.base_model, str(first_path), adapter_name=first_name
            )
            for adapter_name, adapter_path in lora_dirs.items():
                if adapter_name != first_name:
                    self.base_model.load_adapter(str(adapter_path), adapter_name=adapter_name)
            self._has_peft_adapters = True

        hidden_size = self.base_model.config.hidden_size
        self.heads = nn.ModuleDict(
            {
                "intent": nn.Linear(hidden_size, len(ALL_CAPABILITY_INTENTS)),
                "complexity": nn.Linear(hidden_size, len(_TIER_LABELS)),
                "freshness": nn.Linear(hidden_size, 1),
                "scope": nn.Linear(hidden_size, len(_SCOPE_LABELS)),
                "safety": nn.Linear(hidden_size, 1),
                "goal": nn.Linear(hidden_size, len(ALL_COGNITIVE_GOALS)),
                "knowledge_source": nn.Linear(hidden_size, len(ALL_KNOWLEDGE_SOURCES)),
                "grounding_policy": nn.Linear(hidden_size, len(ALL_GROUNDING_POLICIES)),
                "reasoning_mode": nn.Linear(hidden_size, len(ALL_REASONING_MODES)),
                "ambiguity_policy": nn.Linear(hidden_size, len(ALL_AMBIGUITY_POLICIES)),
                "persona_posture": nn.Linear(hidden_size, len(ALL_PERSONA_POSTURES)),
                "output_style": nn.Linear(hidden_size, len(ALL_OUTPUT_STYLES)),
            }
        )
        heads_ckpt = model_dir / "stage2_heads.pt"
        if heads_ckpt.exists():
            state = torch.load(str(heads_ckpt), map_location="cpu")
            self.heads.load_state_dict(state, strict=False)

        self.base_model.eval()
        self.heads.eval()
        self._pool = ThreadPoolExecutor(max_workers=len(self.heads))

    def _run_forward(self, text: str) -> Dict[str, np.ndarray]:
        torch = self.torch
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=1024,
            return_tensors="pt",
        )
        with torch.inference_mode():
            outputs = self.base_model(**enc)
            # Mean pool over attention mask (works cleanly for ModernBERT)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

            # Execute all 5 classification heads concurrently on the shared representation
            futures = {
                name: self._pool.submit(lambda h=head, p=pooled: h(p).cpu().numpy()[0])
                for name, head in self.heads.items()
            }
            return {name: fut.result() for name, fut in futures.items()}

    def predict(self, text: str) -> Dict[str, np.ndarray]:
        if Config.STAGE2_USE_ZEROGPU:
            try:
                import spaces

                @spaces.GPU(duration=10)
                def _gpu_forward(inp_text: str):
                    self.base_model.to("cuda")
                    self.heads.to("cuda")
                    enc = self.tokenizer(inp_text, truncation=True, max_length=1024, return_tensors="pt").to("cuda")
                    with self.torch.inference_mode():
                        outputs = self.base_model(**enc)
                        mask = enc["attention_mask"].unsqueeze(-1).float()
                        pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                        return {k: head(pooled).cpu().numpy()[0] for k, head in self.heads.items()}

                return _gpu_forward(text)
            except Exception as exc:
                logger.warning("ZeroGPU Stage 2 offload failed (%s); falling back to CPU.", exc)

        return self._run_forward(text)


class ONNXMultiHeadModernBERT:
    """CPU-optimized ONNX Runtime inference for exported 5-head ModernBERT."""

    def __init__(self, model_dir: Path) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        onnx_path = model_dir / "stage2_modernbert.onnx"
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    def predict(self, text: str) -> Dict[str, np.ndarray]:
        enc = self.tokenizer(text, truncation=True, max_length=1024, return_tensors="np")
        feed = {
            k: v.astype(np.int64)
            for k, v in enc.items()
            if k in {inp.name for inp in self.session.get_inputs()}
        }
        outputs = self.session.run(None, feed)
        names = [out.name for out in self.session.get_outputs()]
        return {name: arr[0] for name, arr in zip(names, outputs)}


class Stage2ModernBERTClassifier:
    """
    Stage 2 Classifier supporting:
      - `onnx_cpu`: Exported 5-head ModernBERT ONNX on CPU
      - `pytorch_multilora`: Shared ModernBERT-base + 5 PEFT LoRA heads (CPU or `@spaces.GPU`)
      - `calibrated_surrogate`: Zero-checkpoint multi-signal 5-head estimator
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._initialized = False
        self._backend_name = "calibrated_surrogate"
        self._model: Any = None

    def _init_if_needed(self) -> None:
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return

            model_dir = Path(Config.STAGE2_MODEL_DIR)
            if not model_dir.is_absolute():
                # Resolve relative to backend/ directory
                model_dir = Path(__file__).resolve().parent.parent.parent / model_dir

            if (model_dir / "stage2_modernbert.onnx").exists():
                try:
                    self._model = ONNXMultiHeadModernBERT(model_dir)
                    self._backend_name = "modernbert_onnx_cpu"
                    self._initialized = True
                    return
                except Exception as exc:
                    logger.warning("Failed to load Stage 2 ONNX model (%s); checking PyTorch.", exc)

            if (model_dir / "stage2_heads.pt").exists():
                try:
                    self._model = MultiLoRAModernBERTPyTorch(model_dir)
                    self._backend_name = (
                        "modernbert_multilora_zerogpu"
                        if Config.STAGE2_USE_ZEROGPU
                        else "modernbert_multilora_cpu"
                    )
                    self._initialized = True
                    return
                except Exception as exc:
                    logger.warning("Failed to load Stage 2 PyTorch Multi-LoRA (%s); using surrogate.", exc)

            self._backend_name = "calibrated_surrogate"
            self._initialized = True

    def _heads_to_result(
        self,
        logits: Dict[str, np.ndarray],
        request: PipelineRequest,
        stage0: Stage0Result,
        stage1: Stage1Result,
        t0: float,
    ) -> Stage2Result:
        intent_probs_arr = _sigmoid(logits["intent"])
        capability_probs = {
            name: float(p) for name, p in zip(ALL_CAPABILITY_INTENTS, intent_probs_arr)
        }

        tier_probs = _softmax(logits["complexity"])
        tier_idx = int(np.argmax(tier_probs))
        model_tier = ModelTier(_TIER_LABELS[tier_idx])

        freshness_prob = float(_sigmoid(logits["freshness"])[0])
        scope_probs = _softmax(logits["scope"])
        scope = RetrievalScope(_SCOPE_LABELS[int(np.argmax(scope_probs))])
        safety_risk = float(_sigmoid(logits["safety"])[0])

        dimensions: Optional[RoutingDimensions] = None
        q = stage0.cleaned_query or request.question
        art_spec = detect_requested_artifact_spec(q)
        if "goal" in logits and "output_style" in logits:
            th = Config.ROUTER_STAGE2_MULTILABEL_THRESHOLD
            g_probs_arr = _sigmoid(logits["goal"])
            goal_probs = {k: round(float(v), 4) for k, v in zip(ALL_COGNITIVE_GOALS, g_probs_arr)}
            ranked_goals = sorted(goal_probs.items(), key=lambda kv: kv[1], reverse=True)
            primary_goal = CognitiveGoal(ranked_goals[0][0])
            sec_goals = [CognitiveGoal(g) for g, p in ranked_goals[1:3] if p >= th]

            def _decode_multilabel(head_key: str, all_labels: List[str], enum_cls, default_val):
                if head_key not in logits:
                    return [default_val]
                probs_arr = _sigmoid(logits[head_key])
                ranked = sorted(zip(all_labels, probs_arr), key=lambda kv: float(kv[1]), reverse=True)
                chosen = [enum_cls(lbl) for lbl, p in ranked if float(p) >= th]
                if not chosen:
                    chosen = [enum_cls(ranked[0][0])]
                return chosen

            k_srcs = _decode_multilabel("knowledge_source", ALL_KNOWLEDGE_SOURCES, KnowledgeSource, KnowledgeSource.PARAMETRIC_PRIMARY)
            g_pols = _decode_multilabel("grounding_policy", ALL_GROUNDING_POLICIES, GroundingPolicy, GroundingPolicy.PARAMETRIC_ONLY)
            r_mods = _decode_multilabel("reasoning_mode", ALL_REASONING_MODES, ReasoningMode, ReasoningMode.STRUCTURED_SYNTHESIS)
            a_pol = (
                AmbiguityPolicy(ALL_AMBIGUITY_POLICIES[int(np.argmax(_softmax(logits["ambiguity_policy"])))])
                if "ambiguity_policy" in logits
                else AmbiguityPolicy.ANSWER_DIRECTLY
            )
            p_poss = _decode_multilabel("persona_posture", ALL_PERSONA_POSTURES, PersonaPosture, PersonaPosture.DIRECT_CONCISE)
            o_stys = _decode_multilabel("output_style", ALL_OUTPUT_STYLES, OutputStyle, OutputStyle.SHORT_DIRECT)
            if art_spec and art_spec.get("format") and OutputStyle.INTERACTIVE_ARTIFACT not in o_stys:
                o_stys.append(OutputStyle.INTERACTIVE_ARTIFACT)

            dimensions = RoutingDimensions(
                cognitive_goal=primary_goal,
                secondary_goals=sec_goals,
                knowledge_sources=k_srcs,
                grounding_policies=g_pols,
                reasoning_modes=r_mods,
                ambiguity_policy=a_pol,
                persona_postures=p_poss,
                output_styles=o_stys,
                artifact_format=(art_spec or {}).get("format"),
                target_pages=(art_spec or {}).get("target_pages"),
                goal_probs=goal_probs,
            )

        return self._finalize_stage2(
            capability_probs=capability_probs,
            model_tier=model_tier,
            freshness_prob=freshness_prob,
            scope=scope,
            safety_risk=safety_risk,
            dimensions=dimensions,
            request=request,
            stage0=stage0,
            stage1=stage1,
            t0=t0,
        )

    def _surrogate_predict(
        self,
        request: PipelineRequest,
        stage0: Stage0Result,
        stage1: Stage1Result,
        t0: float,
    ) -> Stage2Result:
        """
        Multi-signal 5-head surrogate when fine-tuned ModernBERT weights aren't present yet.
        Combines Stage 1 calibrated route probs with multi-head lexical, temporal,
        structural, and document-context signals.
        """
        q = stage0.cleaned_query or request.question
        has_doc = bool(request.filename or request.attachments)
        has_workspace_docs = bool(request.available_documents)
        words = q.split()

        # Start from Stage 1 calibrated probabilities
        probs: Dict[str, float] = {k: float(stage1.all_probs.get(k, 0.05)) for k in ALL_CAPABILITY_INTENTS}

        has_temporal = bool(_TEMPORAL_FRESHNESS_RE.search(q))
        has_graph = bool(_GRAPH_SYNTHESIS_RE.search(q))
        has_deep = bool(_DEEP_REASONING_RE.search(q))
        has_full_doc = bool(_FULL_DOC_RE.search(q))
        has_code = bool(_CODE_SIGNAL_RE.search(q))
        has_debug = bool(_DEBUG_SIGNAL_RE.search(q))
        has_arch = bool(_ARCHITECTURE_BLUEPRINT_RE.search(q))
        has_memory_cue = bool(_MEMORY_RECALL_RE.search(q))
        has_creative = bool(_CREATIVE_SIGNAL_RE.search(q))
        has_local_rag = bool(_LOCAL_RAG_SIGNAL_RE.search(q))
        comp_scores = stage1.comparison_scores or {}
        sem_best_cluster = max(comp_scores.items(), key=lambda kv: kv[1])[0] if comp_scores else ""
        sem_best_score = comp_scores.get(sem_best_cluster, 0.0) if sem_best_cluster else 0.0

        ctx_tail = (request.conversation_context or "")[-1800:]
        ctx_has_code = bool(ctx_tail) and ("```" in ctx_tail or bool(_CODE_SIGNAL_RE.search(ctx_tail)))
        is_elliptical_followup = bool(_ELLIPTICAL_FOLLOWUP_RE.search(q))
        is_code_followup = (
            ctx_has_code
            and (is_elliptical_followup or len(words) <= 9)
            and not has_temporal
            and not has_doc
            and not has_workspace_docs
            and not stage0.force_web
            and request.search_type != "open"
        )
        if is_code_followup:
            has_code = True
        is_chitchat = bool(_CONVERSATIONAL_CHITCHAT_RE.match(q)) and not (
            has_doc or has_code or has_graph or has_deep or has_local_rag or has_arch
        )

        # Social pleasantries containing "today" (e.g., "how are you doing today") aren't web queries
        if is_chitchat:
            has_temporal = False
            probs["direct"] = max(probs["direct"], 0.88)

        # Head 3: Temporal freshness
        freshness_prob = 0.88 if has_temporal else 0.15

        # Multi-dimensional evergreen engineering & comparison disambiguation
        is_evergreen_arch = (
            (has_arch or (sem_best_cluster == "design_architecture" and sem_best_score >= 0.25))
            and not has_temporal
            and not has_doc
            and not has_workspace_docs
            and not stage0.force_web
            and request.search_type != "open"
        )
        is_evergreen_tech_compare = (
            (has_graph or (sem_best_cluster == "compare_tech_evergreen" and sem_best_score >= 0.25))
            and not has_temporal
            and not has_doc
            and not has_workspace_docs
            and not has_local_rag
            and not stage0.force_web
            and request.search_type != "open"
        )

        # Boost/suppress capability probabilities cleanly with multi-label support
        if has_code or has_debug:
            probs["code_agent"] = max(probs["code_agent"], 0.88 if is_code_followup else (0.84 if len(words) >= 4 else 0.72))
            if is_code_followup or has_debug:
                probs["web_search"] = min(probs.get("web_search", 0.2), 0.22)
        if is_evergreen_tech_compare and not has_deep:
            probs["direct"] = max(probs["direct"], 0.86)
            probs["web_search"] = min(probs.get("web_search", 0.2), 0.25)
            probs["graph_rag"] = min(probs.get("graph_rag", 0.2), 0.35)
        if is_evergreen_arch and not (has_code and not has_arch) and not is_evergreen_tech_compare:
            probs["direct"] = max(probs["direct"], 0.88)
            probs["web_search"] = min(probs.get("web_search", 0.2), 0.22)
        if has_creative and not has_doc:
            probs["creative_chat"] = max(probs["creative_chat"], 0.83)
        if has_temporal:
            probs["web_search"] = max(probs["web_search"], 0.86)
        if has_deep and (len(words) >= 9 or has_temporal or has_graph):
            if not (is_evergreen_arch and not has_temporal and not has_doc):
                probs["deep_research"] = max(probs["deep_research"], 0.82)

        if has_doc or (has_workspace_docs and (has_local_rag or has_full_doc or (has_graph and not has_temporal))):
            if has_graph:
                probs["graph_rag"] = max(probs["graph_rag"], 0.85)
            elif has_local_rag or has_full_doc:
                probs["local_rag"] = max(probs["local_rag"], 0.87)
            elif not has_temporal and not has_code and not has_creative:
                # With an attached document, factual questions default toward local_rag
                probs["local_rag"] = max(probs["local_rag"], 0.78)
        elif (
            has_workspace_docs
            and not has_temporal
            and request.search_type != "open"
            and not stage0.force_web
            and not is_chitchat
            and not has_code
            and not has_creative
        ):
            # Follow-up question inside a session that already has uploaded documents:
            # keep local_rag active for non-temporal queries instead of dropping docs to web-only.
            probs["local_rag"] = max(probs["local_rag"], 0.78)
            if has_deep:
                probs["deep_research"] = max(probs["deep_research"], 0.80)
        else:
            # Without any document, suppress local_rag & graph_rag unless explicitly referencing docs
            probs["local_rag"] = min(probs["local_rag"], 0.35 if not has_local_rag else 0.62)
            probs["graph_rag"] = min(probs["graph_rag"], 0.40 if not has_graph else 0.65)
            is_concept_teach = (
                bool(_CONCEPT_TEACH_RE.search(q))
                and not has_temporal
                and not has_graph
                and not has_deep
                and not has_code
                and not stage0.force_web
                and request.search_type != "open"
            )
            if is_concept_teach:
                probs["direct"] = max(probs["direct"], 0.84)
                probs["web_search"] = min(probs.get("web_search", 0.2), 0.30)
            elif (
                not is_chitchat
                and not is_evergreen_arch
                and not is_evergreen_tech_compare
                and not has_memory_cue
                and probs.get("direct", 0.0) < 0.45
                and not has_code
                and not has_debug
                and not has_creative
                and not has_deep
                and not has_temporal
                and not (bool(ctx_tail) and is_elliptical_followup)
                and len(words) >= 5
            ):
                # General knowledge / real-world query without file -> web_search candidate
                probs["web_search"] = max(probs["web_search"], 0.72)

        if stage0.force_closed:
            probs["web_search"] = 0.05
            if has_graph:
                probs["graph_rag"] = max(probs["graph_rag"], 0.88)
            else:
                probs["local_rag"] = max(probs["local_rag"], 0.88)

        # Head 2: Complexity & Model Tier
        if has_deep or has_graph or probs["deep_research"] >= 0.75 or probs["graph_rag"] >= 0.75:
            if is_evergreen_tech_compare and not has_doc and not has_temporal:
                model_tier = ModelTier.BALANCED_FLAGSHIP
            else:
                model_tier = ModelTier.DEEP_REASONING
        elif is_evergreen_arch:
            model_tier = ModelTier.BALANCED_FLAGSHIP
        elif len(words) <= 6 and probs["direct"] >= 0.70 and not has_code and not has_doc:
            model_tier = ModelTier.FAST_WORKHORSE
        else:
            model_tier = ModelTier.BALANCED_FLAGSHIP

        # Head 4: Retrieval Scope & Granularity
        top_cand = max(probs.items(), key=lambda kv: kv[1])[0]
        if top_cand == "graph_rag":
            scope = RetrievalScope.GLOBAL_SYNTHESIS_GRAPHRAG
        elif top_cand == "local_rag":
            if has_full_doc and not stage0.large_doc_rag and has_doc:
                scope = RetrievalScope.FULL_DOCUMENT
            elif (
                has_workspace_docs
                and not has_doc
                and not has_local_rag
                and not has_full_doc
                and not stage0.force_closed
                and request.search_type == "hybrid"
            ):
                # On topical follow-ups in hybrid mode, search BOTH session PDFs and web concurrently
                scope = RetrievalScope.HYBRID_RAG_WEB
            else:
                scope = RetrievalScope.LOCAL_FACT_RAG
        elif top_cand == "web_search":
            scope = RetrievalScope.LIVE_WEB
        elif top_cand == "deep_research":
            scope = RetrievalScope.HYBRID_RAG_WEB if has_doc else RetrievalScope.LIVE_WEB
        elif top_cand == "code_agent" and has_doc:
            scope = RetrievalScope.LOCAL_FACT_RAG
        else:
            scope = INTENT_TO_DEFAULT_SCOPE.get(top_cand, RetrievalScope.NONE)

        # Head 5: Safety verification
        safety_risk = stage0.safety_score

        # 5D Multi-Select Dimensional Synthesis for Surrogate
        base_dims = default_dimensions_for_intent(IntentClass(top_cand), scope)
        dim_kw: Dict[str, Any] = {
            "cognitive_goal": base_dims.cognitive_goal,
            "secondary_goals": list(base_dims.secondary_goals),
            "knowledge_sources": list(base_dims.resolved_knowledge_sources()),
            "grounding_policies": list(base_dims.resolved_grounding_policies()),
            "reasoning_modes": list(base_dims.resolved_reasoning_modes()),
            "ambiguity_policy": base_dims.ambiguity_policy,
            "persona_postures": list(base_dims.resolved_persona_postures()),
            "output_styles": list(base_dims.resolved_output_styles()),
            "goal_probs": dict((stage1.dimension_probs or {}).get("cognitive_goal", {})),
        }

        art_spec = detect_requested_artifact_spec(q)
        wants_table = bool(has_graph or re.search(r"\b(?:table|matrix|comparison|compare|vs\.?|versus)\b", q, re.IGNORECASE))
        wants_explain = bool(_CONCEPT_TEACH_RE.search(q))

        if is_chitchat:
            dim_kw["cognitive_goal"] = CognitiveGoal.CASUAL_SOCIAL
            dim_kw["persona_postures"] = [PersonaPosture.WARM_COMPANION]
            dim_kw["output_styles"] = [OutputStyle.CONVERSATIONAL_PROSE]
            dim_kw["reasoning_modes"] = [ReasoningMode.FAST_DIRECT]
        elif has_memory_cue and not has_doc:
            dim_kw["cognitive_goal"] = CognitiveGoal.RECALL_MEMORY
            dim_kw["knowledge_sources"] = [KnowledgeSource.WORKSPACE_MEMORY]
            dim_kw["grounding_policies"] = [GroundingPolicy.MEMORY_GROUNDED]
            dim_kw["reasoning_modes"] = [ReasoningMode.FAST_DIRECT]
            dim_kw["persona_postures"] = [PersonaPosture.DIRECT_CONCISE]
            dim_kw["output_styles"] = [OutputStyle.SHORT_DIRECT]
        elif is_evergreen_tech_compare:
            dim_kw["cognitive_goal"] = CognitiveGoal.COMPARE_EVALUATE
            dim_kw["knowledge_sources"] = [KnowledgeSource.PARAMETRIC_PRIMARY]
            dim_kw["grounding_policies"] = [GroundingPolicy.PARAMETRIC_ONLY]
            dim_kw["reasoning_modes"] = [ReasoningMode.STRUCTURED_SYNTHESIS]
            dim_kw["ambiguity_policy"] = AmbiguityPolicy.ANSWER_DIRECTLY
            dim_kw["persona_postures"] = [PersonaPosture.SENIOR_ARCHITECT_MENTOR]
            dim_kw["output_styles"] = [OutputStyle.COMPARISON_TABLE]
        elif is_evergreen_arch:
            dim_kw["cognitive_goal"] = CognitiveGoal.IMPLEMENT_GUIDANCE
            dim_kw["secondary_goals"] = [CognitiveGoal.DESIGN_ARCHITECTURE]
            if has_temporal or stage0.force_web:
                dim_kw["knowledge_sources"] = [KnowledgeSource.HYBRID_WEB_PARAMETRIC, KnowledgeSource.PARAMETRIC_PRIMARY, KnowledgeSource.LIVE_WEB]
                dim_kw["grounding_policies"] = [GroundingPolicy.ENRICHMENT_BLEND, GroundingPolicy.WEB_OPTIONAL_VERIFY]
            else:
                dim_kw["knowledge_sources"] = [KnowledgeSource.PARAMETRIC_PRIMARY]
                dim_kw["grounding_policies"] = [GroundingPolicy.WEB_OPTIONAL_VERIFY]
            dim_kw["reasoning_modes"] = [ReasoningMode.STRUCTURED_SYNTHESIS]
            dim_kw["ambiguity_policy"] = AmbiguityPolicy.STATE_ASSUMPTIONS_AND_ANSWER
            dim_kw["persona_postures"] = [PersonaPosture.SENIOR_ARCHITECT_MENTOR]
            styles = [OutputStyle.STRUCTURED_BLUEPRINT]
            if wants_table or bool(re.search(r"\boid[cs]\b.+\boauth|\boauth\b.+\boid[cs]\b", q, re.IGNORECASE)):
                styles.append(OutputStyle.COMPARISON_TABLE)
                dim_kw["secondary_goals"].append(CognitiveGoal.COMPARE_EVALUATE)
            if has_code:
                styles.append(OutputStyle.RUNNABLE_CODE)
            dim_kw["output_styles"] = styles
        elif has_debug:
            dim_kw["cognitive_goal"] = CognitiveGoal.DEBUG_TROUBLESHOOT
            dim_kw["persona_postures"] = [PersonaPosture.PEER_ENGINEER]
            dim_kw["output_styles"] = [OutputStyle.RUNNABLE_CODE]
            dim_kw["reasoning_modes"] = [ReasoningMode.DEEP_REASONING]
        elif has_graph:
            dim_kw["cognitive_goal"] = CognitiveGoal.COMPARE_EVALUATE
            dim_kw["output_styles"] = [OutputStyle.COMPARISON_TABLE]
            if has_doc or scope in (RetrievalScope.LIVE_WEB, RetrievalScope.HYBRID_RAG_WEB):
                dim_kw["output_styles"].append(OutputStyle.EVIDENCE_CITED_REPORT)
            dim_kw["reasoning_modes"] = [ReasoningMode.DEEP_REASONING if has_doc else ReasoningMode.STRUCTURED_SYNTHESIS]
        elif wants_explain and not has_doc and not has_temporal:
            dim_kw["cognitive_goal"] = CognitiveGoal.LEARN_CONCEPT
            dim_kw["knowledge_sources"] = [KnowledgeSource.PARAMETRIC_PRIMARY]
            dim_kw["grounding_policies"] = [GroundingPolicy.PARAMETRIC_ONLY]
            dim_kw["persona_postures"] = [PersonaPosture.SOCRATIC_TUTOR]
            dim_kw["output_styles"] = [OutputStyle.STUDY_GUIDE_NOTES]
            dim_kw["reasoning_modes"] = [ReasoningMode.STRUCTURED_SYNTHESIS]
        elif has_full_doc and (has_doc or has_workspace_docs):
            dim_kw["cognitive_goal"] = CognitiveGoal.SUMMARIZE_DISTILL
            dim_kw["knowledge_sources"] = [KnowledgeSource.INTERNAL_RAG]
            dim_kw["grounding_policies"] = [GroundingPolicy.STRICT_GROUNDING]
            dim_kw["output_styles"] = [OutputStyle.STUDY_GUIDE_NOTES if "note" in q.lower() else OutputStyle.EXECUTIVE_BRIEF]
            if wants_table:
                dim_kw["output_styles"].append(OutputStyle.COMPARISON_TABLE)

        # Multi-select source & style enrichments across remaining routes
        if scope == RetrievalScope.HYBRID_RAG_WEB:
            dim_kw["knowledge_sources"] = [KnowledgeSource.HYBRID_WEB_INTERNAL, KnowledgeSource.INTERNAL_RAG, KnowledgeSource.LIVE_WEB]
            dim_kw["grounding_policies"] = [GroundingPolicy.STRICT_GROUNDING, GroundingPolicy.ENRICHMENT_BLEND]
        elif (has_temporal or top_cand == "web_search") and not has_doc and (has_code or has_arch or is_evergreen_arch or wants_explain):
            dim_kw["knowledge_sources"] = [KnowledgeSource.HYBRID_WEB_PARAMETRIC, KnowledgeSource.PARAMETRIC_PRIMARY, KnowledgeSource.LIVE_WEB]
            dim_kw["grounding_policies"] = [GroundingPolicy.ENRICHMENT_BLEND, GroundingPolicy.WEB_OPTIONAL_VERIFY]
            if has_arch:
                dim_kw["cognitive_goal"] = CognitiveGoal.IMPLEMENT_GUIDANCE
                if CognitiveGoal.DESIGN_ARCHITECTURE not in dim_kw["secondary_goals"]:
                    dim_kw["secondary_goals"] = [*dim_kw["secondary_goals"], CognitiveGoal.DESIGN_ARCHITECTURE]
                dim_kw["reasoning_modes"] = [ReasoningMode.STRUCTURED_SYNTHESIS]
                if PersonaPosture.SENIOR_ARCHITECT_MENTOR not in dim_kw["persona_postures"]:
                    dim_kw["persona_postures"] = [PersonaPosture.SENIOR_ARCHITECT_MENTOR, *dim_kw["persona_postures"]]
                if OutputStyle.STRUCTURED_BLUEPRINT not in dim_kw["output_styles"]:
                    dim_kw["output_styles"] = [OutputStyle.STRUCTURED_BLUEPRINT, OutputStyle.EVIDENCE_CITED_REPORT]
                if wants_table or bool(re.search(r"\boid[cs]\b.+\boauth|\boauth\b.+\boid[cs]\b", q, re.IGNORECASE)):
                    dim_kw["output_styles"] = [*dim_kw["output_styles"], OutputStyle.COMPARISON_TABLE]
        elif top_cand in ("web_search", "deep_research") and wants_table and OutputStyle.COMPARISON_TABLE not in dim_kw["output_styles"]:
            dim_kw["output_styles"] = [*dim_kw["output_styles"], OutputStyle.COMPARISON_TABLE]
        if wants_explain and PersonaPosture.SOCRATIC_TUTOR not in dim_kw["persona_postures"] and not is_chitchat and has_doc:
            dim_kw["persona_postures"] = [*dim_kw["persona_postures"], PersonaPosture.SOCRATIC_TUTOR]

        if art_spec:
            if art_spec.get("format"):
                dim_kw["output_styles"] = [*dim_kw["output_styles"], OutputStyle.INTERACTIVE_ARTIFACT]
                dim_kw["artifact_format"] = art_spec["format"]
            if art_spec.get("target_pages"):
                dim_kw["target_pages"] = art_spec["target_pages"]

        dims = RoutingDimensions(**dim_kw)

        return self._finalize_stage2(
            capability_probs=probs,
            model_tier=model_tier,
            freshness_prob=freshness_prob,
            scope=scope,
            safety_risk=safety_risk,
            dimensions=dims,
            request=request,
            stage0=stage0,
            stage1=stage1,
            t0=t0,
        )

    def _finalize_stage2(
        self,
        capability_probs: Dict[str, float],
        model_tier: ModelTier,
        freshness_prob: float,
        scope: RetrievalScope,
        safety_risk: float,
        request: PipelineRequest,
        stage0: Stage0Result,
        stage1: Stage1Result,
        t0: float,
        dimensions: Optional[RoutingDimensions] = None,
    ) -> Stage2Result:
        # Rank capability routes
        ranked = sorted(capability_probs.items(), key=lambda kv: kv[1], reverse=True)
        top_intent_str, top_conf = ranked[0]
        top_intent = IntentClass(top_intent_str)

        active_caps = [
            name for name, p in ranked if p >= Config.ROUTER_STAGE2_MULTILABEL_THRESHOLD
        ]
        if not active_caps:
            active_caps = [top_intent_str]

        # Enforce Stage 0 overrides & modality policies
        if stage0.model_tier_override is not None:
            model_tier = stage0.model_tier_override
        elif top_intent in (IntentClass.DEEP_RESEARCH, IntentClass.GRAPH_RAG):
            model_tier = ModelTier.DEEP_REASONING

        if stage0.large_doc_rag and scope == RetrievalScope.FULL_DOCUMENT:
            scope = RetrievalScope.LOCAL_FACT_RAG

        resolved_dims = dimensions or default_dimensions_for_intent(top_intent, scope)
        dims_reasoning = resolved_dims.resolved_reasoning_modes()

        effort = INTENT_TO_DEFAULT_EFFORT.get(top_intent.value, ReasoningEffort.MEDIUM)
        if model_tier == ModelTier.DEEP_REASONING or any(
            rm in (ReasoningMode.DEEP_REASONING, ReasoningMode.PARALLEL_MAP_REDUCE) for rm in dims_reasoning
        ):
            effort = ReasoningEffort.HIGH
        elif ReasoningMode.STRUCTURED_SYNTHESIS in dims_reasoning and effort == ReasoningEffort.LOW:
            effort = ReasoningEffort.MEDIUM
        elif model_tier == ModelTier.FAST_WORKHORSE and effort == ReasoningEffort.MEDIUM and top_intent == IntentClass.DIRECT and ReasoningMode.FAST_DIRECT in dims_reasoning:
            effort = ReasoningEffort.LOW

        requires_fresh_web = freshness_prob >= 0.60 and not stage0.force_closed
        is_safe = safety_risk < 0.85

        # Determine if Stage 3 LLM Planner & DAG Decomposer is needed
        escalation_reasons: List[str] = []
        if not resolved_dims.all_dimensions_populated():
            escalation_reasons.append(f"missing_dimensions({','.join(resolved_dims.missing_dimensions())})")
        conf_threshold = (
            Config.ROUTER_STAGE2_CONFIDENCE_THRESHOLD
            if self._model is not None
            else min(Config.ROUTER_STAGE2_CONFIDENCE_THRESHOLD, 0.35)
        )
        if top_conf < conf_threshold:
            escalation_reasons.append(f"low_confidence({top_conf:.2f}<{conf_threshold})")
        if len(active_caps) > 1 and (not stage1.single_clause or ranked[1][1] >= 0.72):
            escalation_reasons.append(f"multi_label_capabilities({','.join(active_caps)})")
        if (
            stage1.has_unresolved_pronoun
            and request.conversation_context
            and top_intent != IntentClass.CODE_AGENT
        ):
            escalation_reasons.append("unresolved_coreference")
        if not stage1.single_clause:
            escalation_reasons.append("compound_multi_clause")
        if top_intent in (IntentClass.LOCAL_RAG, IntentClass.GRAPH_RAG) and not request.filename and not request.attachments and len(request.available_documents) > 1 and bool(_SINGULAR_DOC_REF_RE.search(stage0.cleaned_query or request.question)):
            escalation_reasons.append("ambiguous_target_document")

        return Stage2Result(
            capability_probs=capability_probs,
            active_capabilities=active_caps,
            top_intent=top_intent,
            top_confidence=float(top_conf),
            model_tier=model_tier,
            reasoning_effort=effort,
            temporal_freshness_prob=float(freshness_prob),
            requires_fresh_web=requires_fresh_web,
            retrieval_scope=scope,
            safety_risk_prob=float(safety_risk),
            is_safe=is_safe,
            needs_stage3_escalation=len(escalation_reasons) > 0,
            escalation_reasons=escalation_reasons,
            dimensions=resolved_dims,
            backend_used=self._backend_name,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def evaluate(
        self,
        request: PipelineRequest,
        stage0: Stage0Result,
        stage1: Stage1Result,
    ) -> Stage2Result:
        t0 = time.perf_counter()
        self._init_if_needed()

        if self._model is not None:
            try:
                logits = self._model.predict(stage0.cleaned_query or request.question)
                return self._heads_to_result(logits, request, stage0, stage1, t0)
            except Exception as exc:
                logger.warning("Stage 2 model forward pass failed (%s); falling back to surrogate.", exc)

        return self._surrogate_predict(request, stage0, stage1, t0)


_stage2_singleton: Optional[Stage2ModernBERTClassifier] = None


def get_stage2_classifier() -> Stage2ModernBERTClassifier:
    global _stage2_singleton
    if _stage2_singleton is None:
        _stage2_singleton = Stage2ModernBERTClassifier()
    return _stage2_singleton
