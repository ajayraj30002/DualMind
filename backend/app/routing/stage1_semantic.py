"""
Stage 1 — Calibrated Embedding Semantic Router (10–25 ms, Local CPU).

Uses Aurelio `semantic-router` (FastEmbed `BAAI/bge-small-en-v1.5` + sparse BM25
hybrid matching + `router.fit()` calibration) when installed and online, with an
in-process calibrated TF-IDF / SentenceTransformer + LogisticRegression fallback for
zero-dependency / offline execution.
"""
from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..config import Config
from ..services.library_service import detect_requested_artifact_spec
from .taxonomy import (
    AmbiguityPolicy,
    CognitiveGoal,
    GroundingPolicy,
    IntentClass,
    KnowledgeSource,
    OutputStyle,
    PersonaPosture,
    PipelineRequest,
    ReasoningMode,
    RetrievalScope,
    RoutingDimensions,
    Stage0Result,
    Stage1Result,
    default_dimensions_for_intent,
)
from .utterances import CALIBRATION_SAMPLES, ROUTE_UTTERANCES, SEMANTIC_COMPARISON_UTTERANCES

logger = logging.getLogger(__name__)

# Single-clause & unresolved follow-up pronoun detectors
_MULTI_CLAUSE_RE = re.compile(
    r"(?:\?\s+\S+|;\s*\S+|\b(?:and\s+then|and\s+also|as\s+well\s+as|followed\s+by|plus\s+also)\b|,\s*(?:and|then|also)\s+(?:can|could|please|check|search|write|summarize|compare)\b)",
    re.IGNORECASE,
)

_UNRESOLVED_PRONOUN_RE = re.compile(
    r"\b(it|its|this|that|those|these|they|their|them|earlier|above|previous|former|latter|there|same)\b"
    r"|^(?:now\s+(?:for|do|about|with)|what\s+about|how\s+about|same\s+(?:for|with))\b",
    re.IGNORECASE,
)


def is_single_clause(text: str) -> bool:
    """Return True when the query represents a single clause without compound sub-tasks."""
    q = (text or "").strip()
    if not q:
        return True
    if _MULTI_CLAUSE_RE.search(q):
        return False
    # Multiple independent sentences with >=3 words each (preserve decimals like "2.0" or "3.11")
    sentences = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", q) if len(s.strip().split()) >= 3]
    return len(sentences) <= 1


def has_unresolved_pronouns(text: str) -> bool:
    """Return True if the query contains follow-up or anaphoric pronouns."""
    q = (text or "").strip()
    if not q:
        return False
    return bool(_UNRESOLVED_PRONOUN_RE.search(q))


class _CalibratedFallbackRouter:
    """
    Zero-external-ML-dependency local CPU fallback implementing TF-IDF unigram/bigram
    cosine similarity plus L2-regularized multinomial logistic (Platt) calibration
    over route utterances and out-of-scope (None) calibration samples.
    """

    def __init__(self) -> None:
        self.routes = list(ROUTE_UTTERANCES.keys())
        self.classes = self.routes + ["__none__"]
        self._vocab: Dict[str, int] = {}
        self._idf: Optional[np.ndarray] = None
        self._route_centroids: Dict[str, np.ndarray] = {}
        self._weights: Optional[np.ndarray] = None
        self._bias: Optional[np.ndarray] = None
        self._fitted = False

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        tokens = re.findall(r"[a-z0-9_]+", (text or "").lower())
        bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        return tokens + bigrams

    def _vectorize(self, texts: List[str]) -> np.ndarray:
        mat = np.zeros((len(texts), len(self._vocab)), dtype=np.float64)
        for row_idx, text in enumerate(texts):
            counts: Dict[int, int] = {}
            for tok in self._tokenize(text):
                col = self._vocab.get(tok)
                if col is not None:
                    counts[col] = counts.get(col, 0) + 1
            for col, cnt in counts.items():
                mat[row_idx, col] = (1.0 + math.log(cnt)) * self._idf[col]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return mat / norms

    def fit(self) -> None:
        texts: List[str] = []
        labels: List[str] = []
        for route_name, utterances in ROUTE_UTTERANCES.items():
            for u in utterances:
                texts.append(u)
                labels.append(route_name)

        # Build vocabulary and smooth IDF from route utterances
        df: Dict[str, int] = {}
        for text in texts:
            for tok in set(self._tokenize(text)):
                df[tok] = df.get(tok, 0) + 1

        self._vocab = {tok: idx for idx, tok in enumerate(sorted(df.keys()))}
        n_docs = len(texts)
        self._idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df[tok])) + 1.0 for tok in sorted(df.keys())],
            dtype=np.float64,
        )

        X_train = self._vectorize(texts)
        for route_name in self.routes:
            idxs = [i for i, lbl in enumerate(labels) if lbl == route_name]
            centroid = X_train[idxs].mean(axis=0)
            norm = np.linalg.norm(centroid)
            self._route_centroids[route_name] = centroid / norm if norm > 0 else centroid

        # Fit multinomial logistic regression calibrator over route + None samples
        cal_texts = list(texts)
        cal_labels = list(labels)
        for sample_text, sample_lbl in CALIBRATION_SAMPLES:
            cal_texts.append(sample_text)
            cal_labels.append(sample_lbl if sample_lbl is not None else "__none__")

        X_cal = self._vectorize(cal_texts)
        feats = self._cosine_features(X_cal)
        cls_to_idx = {c: i for i, c in enumerate(self.classes)}
        y_idx = np.array([cls_to_idx[lbl] for lbl in cal_labels], dtype=np.int64)

        n_samples, n_feats = feats.shape
        n_classes = len(self.classes)
        Y_onehot = np.zeros((n_samples, n_classes), dtype=np.float64)
        Y_onehot[np.arange(n_samples), y_idx] = 1.0

        W = np.zeros((n_feats, n_classes), dtype=np.float64)
        b = np.zeros((1, n_classes), dtype=np.float64)
        lr = 0.8
        reg = 1e-3
        for _ in range(350):
            logits = feats @ W + b
            logits -= np.max(logits, axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
            err = (probs - Y_onehot) / n_samples
            W -= lr * (feats.T @ err + reg * W)
            b -= lr * np.sum(err, axis=0, keepdims=True)

        self._weights = W
        self._bias = b
        self._fitted = True

    def _cosine_features(self, X_norm: np.ndarray) -> np.ndarray:
        cols = [X_norm @ self._route_centroids[r] for r in self.routes]
        return np.column_stack(cols)

    def score(self, text: str) -> Dict[str, float]:
        if not self._fitted:
            self.fit()
        X_q = self._vectorize([text])
        feats = self._cosine_features(X_q)
        logits = (feats @ self._weights + self._bias)[0]
        logits -= np.max(logits)
        exp_l = np.exp(logits)
        probs = exp_l / np.sum(exp_l)
        return {
            cls_name: float(p)
            for cls_name, p in zip(self.classes, probs)
            if cls_name != "__none__"
        }


class _SemanticComparisonIndex:
    """
    Lightweight TF-IDF prototype matcher over SEMANTIC_COMPARISON_UTTERANCES.
    Scores timeless tech comparisons, live-web comparisons, document comparisons,
    architecture blueprints, Socratic conceptual explanations, debugging, and notes.
    """

    def __init__(self) -> None:
        self._clusters = list(SEMANTIC_COMPARISON_UTTERANCES.keys())
        self._vocab: Dict[str, int] = {}
        self._idf: Optional[np.ndarray] = None
        self._centroids: Dict[str, np.ndarray] = {}
        self._fitted = False

    def fit(self) -> None:
        texts: List[str] = []
        labels: List[str] = []
        for cluster_name, examples in SEMANTIC_COMPARISON_UTTERANCES.items():
            for ex in examples:
                texts.append(ex)
                labels.append(cluster_name)

        df: Dict[str, int] = {}
        for t in texts:
            for tok in set(_CalibratedFallbackRouter._tokenize(t)):
                df[tok] = df.get(tok, 0) + 1

        self._vocab = {tok: idx for idx, tok in enumerate(sorted(df.keys()))}
        n_docs = len(texts)
        self._idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df[tok])) + 1.0 for tok in sorted(df.keys())],
            dtype=np.float64,
        )

        mat = self._vectorize(texts)
        for cname in self._clusters:
            idxs = [i for i, lbl in enumerate(labels) if lbl == cname]
            centroid = mat[idxs].mean(axis=0)
            norm = np.linalg.norm(centroid)
            self._centroids[cname] = centroid / norm if norm > 0 else centroid
        self._fitted = True

    def _vectorize(self, texts: List[str]) -> np.ndarray:
        mat = np.zeros((len(texts), len(self._vocab)), dtype=np.float64)
        for row_idx, text in enumerate(texts):
            counts: Dict[int, int] = {}
            for tok in _CalibratedFallbackRouter._tokenize(text):
                col = self._vocab.get(tok)
                if col is not None:
                    counts[col] = counts.get(col, 0) + 1
            for col, cnt in counts.items():
                mat[row_idx, col] = (1.0 + math.log(cnt)) * self._idf[col]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return mat / norms

    def score(self, query: str) -> Dict[str, float]:
        if not self._fitted:
            self.fit()
        q_vec = self._vectorize([query])[0]
        raw = {cname: float(max(0.0, q_vec @ self._centroids[cname])) for cname in self._clusters}
        # Softmax temperature scaling so top semantic prototype clusters stand out cleanly
        temp = 0.14
        exp_vals = {k: math.exp(v / temp) for k, v in raw.items()}
        denom = sum(exp_vals.values()) or 1.0
        return {k: round(v / denom, 4) for k, v in exp_vals.items()}


_S1_COMPARE_STYLE_RE = re.compile(
    r"\b(?:compare|comparison|contrast|versus|vs\.?|table|matrix|trade-?offs?)\b",
    re.IGNORECASE,
)


def _build_stage1_dimensions(
    comparison_scores: Dict[str, float],
    top_route: Optional[str],
    has_doc: bool,
    query: str = "",
) -> Tuple[Dict[str, Dict[str, float]], RoutingDimensions]:
    """Map Stage 1 semantic comparison prototypes + route into preliminary multi-select 5D predictions."""
    best_cluster, best_score = (
        max(comparison_scores.items(), key=lambda kv: kv[1])
        if comparison_scores
        else ("", 0.0)
    )
    goal_probs: Dict[str, float] = {
        CognitiveGoal.DESIGN_ARCHITECTURE.value: round(comparison_scores.get("design_architecture", 0.0), 4),
        CognitiveGoal.IMPLEMENT_GUIDANCE.value: round(comparison_scores.get("design_architecture", 0.0) * 0.92, 4),
        CognitiveGoal.COMPARE_EVALUATE.value: round(
            max(
                comparison_scores.get("compare_tech_evergreen", 0.0),
                comparison_scores.get("compare_live_web", 0.0),
                comparison_scores.get("compare_documents", 0.0),
            ),
            4,
        ),
        CognitiveGoal.LEARN_CONCEPT.value: round(comparison_scores.get("learn_concept", 0.0), 4),
        CognitiveGoal.DEBUG_TROUBLESHOOT.value: round(comparison_scores.get("debug_troubleshoot", 0.0), 4),
        CognitiveGoal.SUMMARIZE_DISTILL.value: round(comparison_scores.get("summarize_distill", 0.0), 4),
    }

    try:
        ic = IntentClass(top_route) if top_route else IntentClass.DIRECT
    except ValueError:
        ic = IntentClass.DIRECT
    scope = RetrievalScope.LOCAL_FACT_RAG if (ic == IntentClass.LOCAL_RAG or has_doc) else RetrievalScope.NONE
    base = default_dimensions_for_intent(ic, scope)
    kwargs = base.model_dump()
    kwargs["goal_probs"] = goal_probs

    has_compare_cue = bool(_S1_COMPARE_STYLE_RE.search(query or "")) or goal_probs[CognitiveGoal.COMPARE_EVALUATE.value] >= 0.22

    if best_score >= 0.24:
        if best_cluster == "design_architecture" and not has_doc:
            styles = [OutputStyle.STRUCTURED_BLUEPRINT]
            if has_compare_cue:
                styles.append(OutputStyle.COMPARISON_TABLE)
            kwargs.update(
                cognitive_goal=CognitiveGoal.DESIGN_ARCHITECTURE,
                secondary_goals=[CognitiveGoal.IMPLEMENT_GUIDANCE] + ([CognitiveGoal.COMPARE_EVALUATE] if has_compare_cue else []),
                knowledge_sources=[KnowledgeSource.PARAMETRIC_PRIMARY],
                grounding_policies=[GroundingPolicy.WEB_OPTIONAL_VERIFY],
                reasoning_modes=[ReasoningMode.STRUCTURED_SYNTHESIS],
                ambiguity_policy=AmbiguityPolicy.STATE_ASSUMPTIONS_AND_ANSWER,
                persona_postures=[PersonaPosture.SENIOR_ARCHITECT_MENTOR],
                output_styles=styles,
            )
            kwargs.pop("knowledge_source", None)
            kwargs.pop("grounding_policy", None)
            kwargs.pop("reasoning_mode", None)
            kwargs.pop("persona_posture", None)
            kwargs.pop("output_style", None)
        elif best_cluster == "compare_tech_evergreen" and not has_doc:
            kwargs.update(
                cognitive_goal=CognitiveGoal.COMPARE_EVALUATE,
                knowledge_sources=[KnowledgeSource.PARAMETRIC_PRIMARY],
                grounding_policies=[GroundingPolicy.PARAMETRIC_ONLY],
                reasoning_modes=[ReasoningMode.STRUCTURED_SYNTHESIS],
                ambiguity_policy=AmbiguityPolicy.ANSWER_DIRECTLY,
                persona_postures=[PersonaPosture.SENIOR_ARCHITECT_MENTOR],
                output_styles=[OutputStyle.COMPARISON_TABLE],
            )
            kwargs.pop("knowledge_source", None)
            kwargs.pop("grounding_policy", None)
            kwargs.pop("reasoning_mode", None)
            kwargs.pop("persona_posture", None)
            kwargs.pop("output_style", None)
        elif best_cluster == "compare_live_web":
            kwargs.update(
                cognitive_goal=CognitiveGoal.COMPARE_EVALUATE,
                knowledge_sources=[KnowledgeSource.LIVE_WEB],
                grounding_policies=[GroundingPolicy.ENRICHMENT_BLEND],
                reasoning_modes=[ReasoningMode.STRUCTURED_SYNTHESIS],
                persona_postures=[PersonaPosture.RESEARCH_ANALYST],
                output_styles=[OutputStyle.COMPARISON_TABLE, OutputStyle.EVIDENCE_CITED_REPORT],
            )
            kwargs.pop("knowledge_source", None)
            kwargs.pop("grounding_policy", None)
            kwargs.pop("reasoning_mode", None)
            kwargs.pop("persona_posture", None)
            kwargs.pop("output_style", None)
        elif best_cluster == "compare_documents" or (has_doc and goal_probs[CognitiveGoal.COMPARE_EVALUATE.value] >= 0.24):
            kwargs.update(
                cognitive_goal=CognitiveGoal.COMPARE_EVALUATE,
                knowledge_sources=[KnowledgeSource.INTERNAL_RAG],
                grounding_policies=[GroundingPolicy.STRICT_GROUNDING],
                reasoning_modes=[ReasoningMode.DEEP_REASONING],
                persona_postures=[PersonaPosture.RESEARCH_ANALYST],
                output_styles=[OutputStyle.COMPARISON_TABLE, OutputStyle.EVIDENCE_CITED_REPORT],
            )
            kwargs.pop("knowledge_source", None)
            kwargs.pop("grounding_policy", None)
            kwargs.pop("reasoning_mode", None)
            kwargs.pop("persona_posture", None)
            kwargs.pop("output_style", None)
        elif best_cluster == "learn_concept" and not has_doc:
            kwargs.update(
                cognitive_goal=CognitiveGoal.LEARN_CONCEPT,
                knowledge_sources=[KnowledgeSource.PARAMETRIC_PRIMARY],
                grounding_policies=[GroundingPolicy.PARAMETRIC_ONLY],
                reasoning_modes=[ReasoningMode.STRUCTURED_SYNTHESIS],
                persona_postures=[PersonaPosture.SOCRATIC_TUTOR],
                output_styles=[OutputStyle.STUDY_GUIDE_NOTES],
            )
            kwargs.pop("knowledge_source", None)
            kwargs.pop("grounding_policy", None)
            kwargs.pop("reasoning_mode", None)
            kwargs.pop("persona_posture", None)
            kwargs.pop("output_style", None)
        elif best_cluster == "debug_troubleshoot":
            kwargs.update(
                cognitive_goal=CognitiveGoal.DEBUG_TROUBLESHOOT,
                knowledge_sources=[KnowledgeSource.PARAMETRIC_PRIMARY if not has_doc else KnowledgeSource.INTERNAL_RAG],
                grounding_policies=[GroundingPolicy.PARAMETRIC_ONLY if not has_doc else GroundingPolicy.STRICT_GROUNDING],
                reasoning_modes=[ReasoningMode.DEEP_REASONING],
                persona_postures=[PersonaPosture.PEER_ENGINEER],
                output_styles=[OutputStyle.RUNNABLE_CODE],
            )
            kwargs.pop("knowledge_source", None)
            kwargs.pop("grounding_policy", None)
            kwargs.pop("reasoning_mode", None)
            kwargs.pop("persona_posture", None)
            kwargs.pop("output_style", None)
        elif best_cluster == "summarize_distill" and has_doc:
            styles = [OutputStyle.STUDY_GUIDE_NOTES if "note" in (query or "").lower() else OutputStyle.EXECUTIVE_BRIEF]
            if has_compare_cue:
                styles.append(OutputStyle.COMPARISON_TABLE)
            kwargs.update(
                cognitive_goal=CognitiveGoal.SUMMARIZE_DISTILL,
                knowledge_sources=[KnowledgeSource.INTERNAL_RAG],
                grounding_policies=[GroundingPolicy.STRICT_GROUNDING],
                reasoning_modes=[ReasoningMode.STRUCTURED_SYNTHESIS],
                persona_postures=[PersonaPosture.EXECUTIVE_BRIEF],
                output_styles=styles,
            )
            kwargs.pop("knowledge_source", None)
            kwargs.pop("grounding_policy", None)
            kwargs.pop("reasoning_mode", None)
            kwargs.pop("persona_posture", None)
            kwargs.pop("output_style", None)

    art_spec = detect_requested_artifact_spec(query)
    if art_spec:
        cur_styles = list(kwargs.get("output_styles") or [kwargs.get("output_style") or OutputStyle.SHORT_DIRECT])
        if art_spec.get("format"):
            if OutputStyle.INTERACTIVE_ARTIFACT not in cur_styles:
                cur_styles.append(OutputStyle.INTERACTIVE_ARTIFACT)
            kwargs["output_styles"] = cur_styles
            kwargs.pop("output_style", None)
            kwargs["artifact_format"] = art_spec["format"]
        if art_spec.get("target_pages"):
            kwargs["target_pages"] = art_spec["target_pages"]

    dims = RoutingDimensions(**kwargs)
    return {"cognitive_goal": goal_probs, "comparison_cluster": comparison_scores}, dims


class Stage1SemanticRouter:
    """
    Stage 1 Calibrated Embedding Router.

    Attempts to initialize Aurelio `semantic-router` (`SemanticRouter` / `HybridRouter`
    with `FastEmbedEncoder` + `BM25Encoder` and `.fit()` calibration). If unavailable
    or offline, seamlessly runs the calibrated TF-IDF + Platt logistic fallback.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._initialized = False
        self._backend_name = "uninitialized"
        self._sr_router: Any = None
        self._fallback = _CalibratedFallbackRouter()
        self._comparison_index = _SemanticComparisonIndex()
        self._score_calibrator: Any = None
        self._route_names = list(ROUTE_UTTERANCES.keys())

    def _init_if_needed(self) -> None:
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return

            # Always fit lightweight fallbacks (<15 ms) so both route & 5D comparison scorers are ready
            self._fallback.fit()
            self._comparison_index.fit()

            use_sr = (
                os.getenv("ENABLE_AURELIO_ROUTER", "false").lower() == "true"
                and os.getenv("DISABLE_SEMANTIC_ROUTER", "false").lower() != "true"
            )
            if use_sr:
                try:
                    self._init_aurelio_semantic_router()
                    self._initialized = True
                    return
                except Exception as exc:
                    logger.info(
                        "Stage 1 semantic-router/FastEmbed unavailable (%s); using calibrated local fallback.",
                        exc,
                    )

            self._backend_name = "calibrated_tfidf_fallback"
            self._initialized = True

    def _init_aurelio_semantic_router(self) -> None:
        """Initialize Aurelio semantic-router 1.x with FastEmbedEncoder + BM25Encoder + fit()."""
        from semantic_router import Route
        from semantic_router.encoders import BM25Encoder, FastEmbedEncoder

        try:
            from semantic_router.routers import HybridRouter as SRRouter
        except ImportError:
            from semantic_router.routers import SemanticRouter as SRRouter

        dense_encoder = FastEmbedEncoder(name=Config.STAGE1_ENCODER_MODEL)
        sparse_encoder = BM25Encoder()

        routes = [
            Route(name=route_name, utterances=utterances)
            for route_name, utterances in ROUTE_UTTERANCES.items()
        ]

        try:
            router = SRRouter(
                encoder=dense_encoder,
                sparse_encoder=sparse_encoder,
                routes=routes,
                auto_sync="local",
            )
        except TypeError:
            router = SRRouter(
                encoder=dense_encoder,
                routes=routes,
                auto_sync="local",
            )

        # Calibrate thresholds/scores with held-out + None samples via router.fit()
        X_cal = [t for t, _ in CALIBRATION_SAMPLES]
        y_cal = [lbl for _, lbl in CALIBRATION_SAMPLES]
        if hasattr(router, "fit"):
            try:
                router.fit(X=X_cal, y=y_cal)
            except Exception as fit_exc:
                logger.debug("semantic-router fit() skipped: %s", fit_exc)

        self._sr_router = router
        self._backend_name = "aurelio_semantic_router_fastembed"

    def _score_via_semantic_router(self, query: str) -> Dict[str, float]:
        """Query Aurelio semantic-router and convert route similarity scores to calibrated probs."""
        res = self._sr_router(query, limit=len(self._route_names))
        raw_scores: Dict[str, float] = {r: 0.0 for r in self._route_names}

        items = res if isinstance(res, list) else [res]
        for item in items:
            name = getattr(item, "name", None)
            score = getattr(item, "similarity_score", None)
            if name in raw_scores and score is not None:
                raw_scores[name] = max(raw_scores[name], float(score))

        # Softmax temperature scaling over route scores + out-of-scope baseline
        # Ensures uncalibrated cosine outputs map to conservative probabilities
        temp = 0.12
        oos_baseline = 0.55
        exp_scores = {k: math.exp(v / temp) for k, v in raw_scores.items()}
        exp_oos = math.exp(oos_baseline / temp)
        denom = sum(exp_scores.values()) + exp_oos
        return {k: v / denom for k, v in exp_scores.items()}

    def evaluate(self, request: PipelineRequest, stage0: Stage0Result) -> Stage1Result:
        t0 = time.perf_counter()
        self._init_if_needed()

        query = stage0.cleaned_query or request.question
        if self._sr_router is not None:
            try:
                probs = self._score_via_semantic_router(query)
                backend = self._backend_name
            except Exception as exc:
                logger.warning("Stage 1 semantic-router scoring error (%s); falling back.", exc)
                probs = self._fallback.score(query)
                backend = "calibrated_tfidf_fallback"
        else:
            probs = self._fallback.score(query)
            backend = self._backend_name

        ranked: List[Tuple[str, float]] = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        top_route, top_prob = ranked[0] if ranked else (None, 0.0)
        second_prob = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = top_prob - second_prob

        single_clause = is_single_clause(query)
        pronouns = has_unresolved_pronouns(query)

        # Attachment / context coherence guard:
        # Don't early-exit to local_rag / graph_rag if user has NO attached document.
        has_doc = bool(request.filename or request.attachments)
        doc_mismatch = (top_route in ("local_rag", "graph_rag")) and not has_doc

        comparison_scores = self._comparison_index.score(query)
        dim_probs, s1_dims = _build_stage1_dimensions(comparison_scores, top_route, has_doc=has_doc, query=query)

        # Calibrated TF-IDF + L2 logistic fallback distributes mass over 8 classes and typically
        # peaks around 0.50-0.80 on clear queries vs Aurelio's sharp 0.92 softmax. Only allow
        # fallback early-exit on unambiguous non-RAG capability routes to protect graph_rag vs local_rag.
        if backend == "calibrated_tfidf_fallback":
            eff_threshold = min(Config.ROUTER_STAGE1_THRESHOLD, 0.70) if top_route in (
                "direct",
                "creative_chat",
                "code_agent",
                "web_search",
            ) else Config.ROUTER_STAGE1_THRESHOLD
        else:
            eff_threshold = Config.ROUTER_STAGE1_THRESHOLD

        early_exit = (
            top_route is not None
            and top_prob >= eff_threshold
            and margin >= Config.ROUTER_STAGE1_MARGIN
            and single_clause
            and not pronouns
            and not stage0.adversarial_detected
            and not stage0.force_closed
            and not stage0.force_web
            and not doc_mismatch
        )

        return Stage1Result(
            route_name=top_route,
            calibrated_prob=float(top_prob),
            second_prob=float(second_prob),
            margin=float(margin),
            all_probs=probs,
            dimension_probs=dim_probs,
            comparison_scores=comparison_scores,
            dimensions=s1_dims,
            single_clause=single_clause,
            has_unresolved_pronoun=pronouns,
            early_exit=early_exit,
            backend_used=backend,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


_stage1_singleton: Optional[Stage1SemanticRouter] = None


def get_stage1_router() -> Stage1SemanticRouter:
    global _stage1_singleton
    if _stage1_singleton is None:
        _stage1_singleton = Stage1SemanticRouter()
    return _stage1_singleton
