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


STAGE1_CLUSTER_CONFIDENCE_THRESHOLD = 0.24

_MULTI_DIM_SINGLE_KEYS = (
    "knowledge_source",
    "grounding_policy",
    "reasoning_mode",
    "persona_posture",
    "output_style",
)


def _tokenize_tfidf(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9_]+", (text or "").lower())
    bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


def _fit_tfidf_vocab_and_idf(texts: List[str]) -> Tuple[Dict[str, int], np.ndarray]:
    df: Dict[str, int] = {}
    for text in texts:
        for tok in set(_tokenize_tfidf(text)):
            df[tok] = df.get(tok, 0) + 1
    vocab = {tok: idx for idx, tok in enumerate(sorted(df.keys()))}
    n_docs = len(texts)
    idf = np.array(
        [math.log((1.0 + n_docs) / (1.0 + df[tok])) + 1.0 for tok in sorted(df.keys())],
        dtype=np.float64,
    )
    return vocab, idf


def _vectorize_tfidf(texts: List[str], vocab: Dict[str, int], idf: np.ndarray) -> np.ndarray:
    mat = np.zeros((len(texts), len(vocab)), dtype=np.float64)
    for row_idx, text in enumerate(texts):
        counts: Dict[int, int] = {}
        for tok in _tokenize_tfidf(text):
            col = vocab.get(tok)
            if col is not None:
                counts[col] = counts.get(col, 0) + 1
        for col, cnt in counts.items():
            mat[row_idx, col] = (1.0 + math.log(cnt)) * idf[col]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return mat / norms


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return arr / norms


def _encode_dense_texts(
    texts: List[str],
    dense_encoder: Optional[Any] = None,
) -> Optional[np.ndarray]:
    """Encode texts using DualMind's shared paraphrase-MiniLM-L3-v2 model when available."""
    if not texts:
        return None
    if dense_encoder is None:
        if (
            os.getenv("DISABLE_STAGE1_DENSE_EMBED", "false").lower() == "true"
            or os.getenv("DISABLE_NEURAL_MEMORY_EMBED", "false").lower() == "true"
        ):
            return None
        try:
            from ..vector_store import _get_embedding_model

            model = _get_embedding_model()
            arr = model.encode(texts)
            return _l2_normalize_rows(arr)
        except Exception as exc:
            logger.debug("Stage 1 shared dense encoder unavailable (%s); using TF-IDF only.", exc)
            return None
    try:
        arr = dense_encoder(texts)
        return _l2_normalize_rows(arr)
    except Exception as exc:
        logger.debug("Stage 1 custom dense encoder failed (%s); using TF-IDF only.", exc)
        return None


class _CalibratedFallbackRouter:
    """
    Hybrid dense (paraphrase-MiniLM-L3-v2) + TF-IDF unigram/bigram cosine similarity
    with L2-regularized multinomial logistic calibration over routes and out-of-scope
    samples. Gracefully degrades to TF-IDF alone when neural embeddings are offline.
    """

    def __init__(self) -> None:
        self.routes = list(ROUTE_UTTERANCES.keys())
        self.classes = self.routes + ["__none__"]
        self._vocab: Dict[str, int] = {}
        self._idf: Optional[np.ndarray] = None
        self._route_centroids: Dict[str, np.ndarray] = {}
        self._dense_route_centroids: Dict[str, np.ndarray] = {}
        self._dense_route_examples: Dict[str, np.ndarray] = {}
        self.has_dense: bool = False
        self._weights: Optional[np.ndarray] = None
        self._bias: Optional[np.ndarray] = None
        self._fitted = False

    def fit(self, dense_encoder: Optional[Any] = None) -> None:
        texts: List[str] = []
        labels: List[str] = []
        for route_name, utterances in ROUTE_UTTERANCES.items():
            for u in utterances:
                texts.append(u)
                labels.append(route_name)

        self._vocab, self._idf = _fit_tfidf_vocab_and_idf(texts)
        X_train = _vectorize_tfidf(texts, self._vocab, self._idf)
        for route_name in self.routes:
            idxs = [i for i, lbl in enumerate(labels) if lbl == route_name]
            centroid = X_train[idxs].mean(axis=0)
            norm = np.linalg.norm(centroid)
            self._route_centroids[route_name] = centroid / norm if norm > 0 else centroid

        cal_texts = list(texts)
        cal_labels = list(labels)
        for sample_text, sample_lbl in CALIBRATION_SAMPLES:
            cal_texts.append(sample_text)
            cal_labels.append(sample_lbl if sample_lbl is not None else "__none__")

        X_cal_tfidf = _vectorize_tfidf(cal_texts, self._vocab, self._idf)
        feats_tfidf = self._cosine_features(X_cal_tfidf, self._route_centroids)

        X_cal_dense = _encode_dense_texts(cal_texts, dense_encoder=dense_encoder)
        self._dense_route_centroids = {}
        self._dense_route_examples = {}
        if X_cal_dense is not None and len(X_cal_dense) == len(cal_texts):
            X_train_dense = X_cal_dense[: len(texts)]
            for route_name in self.routes:
                idxs = [i for i, lbl in enumerate(labels) if lbl == route_name]
                ex_vecs = X_train_dense[idxs]
                self._dense_route_examples[route_name] = ex_vecs
                d_cent = ex_vecs.mean(axis=0)
                d_norm = np.linalg.norm(d_cent)
                self._dense_route_centroids[route_name] = d_cent / d_norm if d_norm > 0 else d_cent
            feats_dense = self._dense_blended_features(X_cal_dense)
            feats = np.hstack([feats_dense, feats_tfidf])
            self.has_dense = True
        else:
            feats = feats_tfidf
            self.has_dense = False

        cls_to_idx = {c: i for i, c in enumerate(self.classes)}
        y_idx = np.array([cls_to_idx[lbl] for lbl in cal_labels], dtype=np.int64)

        n_samples, n_feats = feats.shape
        n_classes = len(self.classes)
        Y_onehot = np.zeros((n_samples, n_classes), dtype=np.float64)
        Y_onehot[np.arange(n_samples), y_idx] = 1.0

        W = np.zeros((n_feats, n_classes), dtype=np.float64)
        b = np.zeros((1, n_classes), dtype=np.float64)
        lr = 1.6
        reg = 3e-4
        for _ in range(1000):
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

    def _cosine_features(self, X_norm: np.ndarray, centroids: Dict[str, np.ndarray]) -> np.ndarray:
        cols = [X_norm @ centroids[r] for r in self.routes]
        return np.column_stack(cols)

    def _dense_blended_features(self, X_norm: np.ndarray) -> np.ndarray:
        cols = []
        for r in self.routes:
            c_sim = X_norm @ self._dense_route_centroids[r]
            ex_sim = np.max(X_norm @ self._dense_route_examples[r].T, axis=1)
            cols.append(0.60 * c_sim + 0.40 * ex_sim)
        return np.column_stack(cols)

    def score(
        self,
        text: str,
        dense_vec: Optional[np.ndarray] = None,
        dense_encoder: Optional[Any] = None,
    ) -> Dict[str, float]:
        if not self._fitted:
            self.fit(dense_encoder=dense_encoder)
        X_q = _vectorize_tfidf([text], self._vocab, self._idf)
        feats_tfidf = self._cosine_features(X_q, self._route_centroids)
        if self.has_dense:
            q_d = dense_vec
            if q_d is None:
                enc = _encode_dense_texts([text], dense_encoder=dense_encoder)
                q_d = enc[0] if enc is not None else None
            if q_d is not None:
                feats_dense = self._dense_blended_features(_l2_normalize_rows(q_d))
                feats = np.hstack([feats_dense, feats_tfidf])
            else:
                feats = np.hstack([np.zeros_like(feats_tfidf), feats_tfidf])
        else:
            feats = feats_tfidf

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
    Hybrid dense (paraphrase-MiniLM-L3-v2) + TF-IDF prototype matcher over
    SEMANTIC_COMPARISON_UTTERANCES across all 14 capability/style clusters.
    """

    def __init__(self) -> None:
        self._clusters = list(SEMANTIC_COMPARISON_UTTERANCES.keys())
        self._vocab: Dict[str, int] = {}
        self._idf: Optional[np.ndarray] = None
        self._centroids: Dict[str, np.ndarray] = {}
        self._dense_centroids: Dict[str, np.ndarray] = {}
        self._dense_examples: Dict[str, np.ndarray] = {}
        self.has_dense: bool = False
        self._fitted = False

    def fit(self, dense_encoder: Optional[Any] = None) -> None:
        texts: List[str] = []
        labels: List[str] = []
        for cluster_name, examples in SEMANTIC_COMPARISON_UTTERANCES.items():
            for ex in examples:
                texts.append(ex)
                labels.append(cluster_name)

        self._vocab, self._idf = _fit_tfidf_vocab_and_idf(texts)
        mat = _vectorize_tfidf(texts, self._vocab, self._idf)
        for cname in self._clusters:
            idxs = [i for i, lbl in enumerate(labels) if lbl == cname]
            centroid = mat[idxs].mean(axis=0)
            norm = np.linalg.norm(centroid)
            self._centroids[cname] = centroid / norm if norm > 0 else centroid

        d_mat = _encode_dense_texts(texts, dense_encoder=dense_encoder)
        self._dense_centroids = {}
        self._dense_examples = {}
        if d_mat is not None and len(d_mat) == len(texts):
            for cname in self._clusters:
                idxs = [i for i, lbl in enumerate(labels) if lbl == cname]
                ex_vecs = d_mat[idxs]
                self._dense_examples[cname] = ex_vecs
                d_cent = ex_vecs.mean(axis=0)
                d_norm = np.linalg.norm(d_cent)
                self._dense_centroids[cname] = d_cent / d_norm if d_norm > 0 else d_cent
            self.has_dense = True
        else:
            self.has_dense = False
        self._fitted = True

    def score(
        self,
        query: str,
        dense_vec: Optional[np.ndarray] = None,
        dense_encoder: Optional[Any] = None,
    ) -> Dict[str, float]:
        if not self._fitted:
            self.fit(dense_encoder=dense_encoder)
        q_vec = _vectorize_tfidf([query], self._vocab, self._idf)[0]
        tfidf_raw = {cname: float(max(0.0, q_vec @ self._centroids[cname])) for cname in self._clusters}

        q_d = dense_vec
        if self.has_dense and q_d is None:
            enc = _encode_dense_texts([query], dense_encoder=dense_encoder)
            q_d = enc[0] if enc is not None else None

        if self.has_dense and q_d is not None:
            q_dn = _l2_normalize_rows(q_d)[0]
            raw: Dict[str, float] = {}
            for cname in self._clusters:
                cent_sim = float(max(0.0, q_dn @ self._dense_centroids[cname]))
                ex_sim = float(max(0.0, float(np.max(self._dense_examples[cname] @ q_dn))))
                dense_sim = 0.60 * cent_sim + 0.40 * ex_sim
                raw[cname] = 0.72 * dense_sim + 0.28 * tfidf_raw[cname]
        else:
            raw = tfidf_raw

        # Softmax temperature scaling so strong prototype matches stand out cleanly
        temp = 0.12 if (self.has_dense and q_d is not None) else 0.14
        max_r = max(raw.values()) if raw else 0.0
        exp_vals = {k: math.exp((v - max_r) / temp) for k, v in raw.items()}
        denom = sum(exp_vals.values()) or 1.0
        return {k: round(v / denom, 4) for k, v in exp_vals.items()}


_S1_COMPARE_STYLE_RE = re.compile(
    r"\b(?:compare|comparison|contrast|versus|vs\.?|table|matrix|trade-?offs?)\b",
    re.IGNORECASE,
)

_S1_FRESH_TEMPORAL_RE = re.compile(
    r"\b(?:today|latest|current(?:ly)?|right\s+now|breaking|202[5-9]|2030|this\s+(?:week|month|year|quarter)|newest|recent(?:ly)?)\b",
    re.IGNORECASE,
)


def _apply_dim_preset(kwargs: Dict[str, Any], updates: Dict[str, Any]) -> None:
    for k in _MULTI_DIM_SINGLE_KEYS:
        kwargs.pop(k, None)
    kwargs.update(updates)


def _build_stage1_dimensions(
    comparison_scores: Dict[str, float],
    top_route: Optional[str],
    has_doc: bool,
    query: str = "",
) -> Tuple[Dict[str, Dict[str, float]], RoutingDimensions, float]:
    """Map Stage 1 semantic comparison prototypes + route into preliminary multi-select 5D predictions."""
    best_cluster, best_score = (
        max(comparison_scores.items(), key=lambda kv: kv[1])
        if comparison_scores
        else ("", 0.0)
    )
    goal_probs: Dict[str, float] = {
        CognitiveGoal.DESIGN_ARCHITECTURE.value: round(comparison_scores.get("design_architecture", 0.0), 4),
        CognitiveGoal.IMPLEMENT_GUIDANCE.value: round(comparison_scores.get("design_architecture", 0.0) * 0.92, 4),
        CognitiveGoal.IMPLEMENT_CODE.value: round(comparison_scores.get("implement_code", 0.0), 4),
        CognitiveGoal.ANALYZE_DATA.value: round(comparison_scores.get("analyze_data", 0.0), 4),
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
        CognitiveGoal.CREATIVE_DRAFT.value: round(comparison_scores.get("creative_draft", 0.0), 4),
        CognitiveGoal.RECALL_MEMORY.value: round(comparison_scores.get("recall_memory", 0.0), 4),
        CognitiveGoal.FACT_LOOKUP.value: round(
            max(
                comparison_scores.get("fact_lookup_doc", 0.0),
                comparison_scores.get("fact_lookup_general", 0.0),
            ),
            4,
        ),
        CognitiveGoal.SYNTHESIZE_RESEARCH.value: round(comparison_scores.get("synthesize_research", 0.0), 4),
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

    if best_score >= STAGE1_CLUSTER_CONFIDENCE_THRESHOLD:
        if best_cluster == "design_architecture" and not has_doc:
            styles = [OutputStyle.STRUCTURED_BLUEPRINT]
            if has_compare_cue:
                styles.append(OutputStyle.COMPARISON_TABLE)
            _apply_dim_preset(kwargs, {
                "cognitive_goal": CognitiveGoal.DESIGN_ARCHITECTURE,
                "secondary_goals": [CognitiveGoal.IMPLEMENT_GUIDANCE] + ([CognitiveGoal.COMPARE_EVALUATE] if has_compare_cue else []),
                "knowledge_sources": [KnowledgeSource.PARAMETRIC_PRIMARY],
                "grounding_policies": [GroundingPolicy.WEB_OPTIONAL_VERIFY],
                "reasoning_modes": [ReasoningMode.STRUCTURED_SYNTHESIS],
                "ambiguity_policy": AmbiguityPolicy.STATE_ASSUMPTIONS_AND_ANSWER,
                "persona_postures": [PersonaPosture.SENIOR_ARCHITECT_MENTOR],
                "output_styles": styles,
            })
        elif best_cluster == "compare_tech_evergreen" and not has_doc:
            _apply_dim_preset(kwargs, {
                "cognitive_goal": CognitiveGoal.COMPARE_EVALUATE,
                "knowledge_sources": [KnowledgeSource.PARAMETRIC_PRIMARY],
                "grounding_policies": [GroundingPolicy.PARAMETRIC_ONLY],
                "reasoning_modes": [ReasoningMode.STRUCTURED_SYNTHESIS],
                "ambiguity_policy": AmbiguityPolicy.ANSWER_DIRECTLY,
                "persona_postures": [PersonaPosture.SENIOR_ARCHITECT_MENTOR],
                "output_styles": [OutputStyle.COMPARISON_TABLE],
            })
        elif best_cluster == "compare_live_web":
            _apply_dim_preset(kwargs, {
                "cognitive_goal": CognitiveGoal.COMPARE_EVALUATE,
                "knowledge_sources": [KnowledgeSource.LIVE_WEB],
                "grounding_policies": [GroundingPolicy.ENRICHMENT_BLEND],
                "reasoning_modes": [ReasoningMode.STRUCTURED_SYNTHESIS],
                "persona_postures": [PersonaPosture.RESEARCH_ANALYST],
                "output_styles": [OutputStyle.COMPARISON_TABLE, OutputStyle.EVIDENCE_CITED_REPORT],
            })
        elif best_cluster == "compare_documents" or (has_doc and goal_probs[CognitiveGoal.COMPARE_EVALUATE.value] >= STAGE1_CLUSTER_CONFIDENCE_THRESHOLD):
            _apply_dim_preset(kwargs, {
                "cognitive_goal": CognitiveGoal.COMPARE_EVALUATE,
                "knowledge_sources": [KnowledgeSource.INTERNAL_RAG],
                "grounding_policies": [GroundingPolicy.STRICT_GROUNDING],
                "reasoning_modes": [ReasoningMode.DEEP_REASONING],
                "persona_postures": [PersonaPosture.RESEARCH_ANALYST],
                "output_styles": [OutputStyle.COMPARISON_TABLE, OutputStyle.EVIDENCE_CITED_REPORT],
            })
        elif best_cluster == "learn_concept" and not has_doc:
            _apply_dim_preset(kwargs, {
                "cognitive_goal": CognitiveGoal.LEARN_CONCEPT,
                "knowledge_sources": [KnowledgeSource.PARAMETRIC_PRIMARY],
                "grounding_policies": [GroundingPolicy.PARAMETRIC_ONLY],
                "reasoning_modes": [ReasoningMode.STRUCTURED_SYNTHESIS],
                "persona_postures": [PersonaPosture.SOCRATIC_TUTOR],
                "output_styles": [OutputStyle.STUDY_GUIDE_NOTES],
            })
        elif best_cluster == "debug_troubleshoot":
            _apply_dim_preset(kwargs, {
                "cognitive_goal": CognitiveGoal.DEBUG_TROUBLESHOOT,
                "knowledge_sources": [KnowledgeSource.PARAMETRIC_PRIMARY if not has_doc else KnowledgeSource.INTERNAL_RAG],
                "grounding_policies": [GroundingPolicy.PARAMETRIC_ONLY if not has_doc else GroundingPolicy.STRICT_GROUNDING],
                "reasoning_modes": [ReasoningMode.DEEP_REASONING],
                "persona_postures": [PersonaPosture.PEER_ENGINEER],
                "output_styles": [OutputStyle.RUNNABLE_CODE],
            })
        elif best_cluster == "summarize_distill" and has_doc:
            styles = [OutputStyle.STUDY_GUIDE_NOTES if "note" in (query or "").lower() else OutputStyle.EXECUTIVE_BRIEF]
            if has_compare_cue:
                styles.append(OutputStyle.COMPARISON_TABLE)
            _apply_dim_preset(kwargs, {
                "cognitive_goal": CognitiveGoal.SUMMARIZE_DISTILL,
                "knowledge_sources": [KnowledgeSource.INTERNAL_RAG],
                "grounding_policies": [GroundingPolicy.STRICT_GROUNDING],
                "reasoning_modes": [ReasoningMode.STRUCTURED_SYNTHESIS],
                "persona_postures": [PersonaPosture.EXECUTIVE_BRIEF],
                "output_styles": styles,
            })
        elif best_cluster == "implement_code":
            _apply_dim_preset(kwargs, {
                "cognitive_goal": CognitiveGoal.IMPLEMENT_CODE,
                "knowledge_sources": [KnowledgeSource.INTERNAL_RAG if has_doc else KnowledgeSource.PARAMETRIC_PRIMARY],
                "grounding_policies": [GroundingPolicy.STRICT_GROUNDING if has_doc else GroundingPolicy.PARAMETRIC_ONLY],
                "reasoning_modes": [ReasoningMode.STRUCTURED_SYNTHESIS],
                "ambiguity_policy": AmbiguityPolicy.STATE_ASSUMPTIONS_AND_ANSWER,
                "persona_postures": [PersonaPosture.PEER_ENGINEER],
                "output_styles": [OutputStyle.RUNNABLE_CODE],
            })
        elif best_cluster == "analyze_data":
            _apply_dim_preset(kwargs, {
                "cognitive_goal": CognitiveGoal.ANALYZE_DATA,
                "knowledge_sources": [KnowledgeSource.INTERNAL_RAG if has_doc else KnowledgeSource.PARAMETRIC_PRIMARY],
                "grounding_policies": [GroundingPolicy.STRICT_GROUNDING if has_doc else GroundingPolicy.PARAMETRIC_ONLY],
                "reasoning_modes": [ReasoningMode.STRUCTURED_SYNTHESIS],
                "persona_postures": [PersonaPosture.RESEARCH_ANALYST],
                "output_styles": [OutputStyle.COMPARISON_TABLE, OutputStyle.EXECUTIVE_BRIEF],
            })
        elif best_cluster == "creative_draft" and not has_doc:
            _apply_dim_preset(kwargs, {
                "cognitive_goal": CognitiveGoal.CREATIVE_DRAFT,
                "knowledge_sources": [KnowledgeSource.PARAMETRIC_PRIMARY],
                "grounding_policies": [GroundingPolicy.PARAMETRIC_ONLY],
                "reasoning_modes": [ReasoningMode.STRUCTURED_SYNTHESIS],
                "persona_postures": [PersonaPosture.CREATIVE_PARTNER],
                "output_styles": [OutputStyle.CONVERSATIONAL_PROSE],
            })
        elif best_cluster == "recall_memory" and not has_doc:
            _apply_dim_preset(kwargs, {
                "cognitive_goal": CognitiveGoal.RECALL_MEMORY,
                "knowledge_sources": [KnowledgeSource.WORKSPACE_MEMORY],
                "grounding_policies": [GroundingPolicy.MEMORY_GROUNDED],
                "reasoning_modes": [ReasoningMode.FAST_DIRECT],
                "persona_postures": [PersonaPosture.DIRECT_CONCISE],
                "output_styles": [OutputStyle.CONVERSATIONAL_PROSE],
            })
        elif best_cluster == "fact_lookup_doc" and has_doc:
            _apply_dim_preset(kwargs, {
                "cognitive_goal": CognitiveGoal.FACT_LOOKUP,
                "knowledge_sources": [KnowledgeSource.INTERNAL_RAG],
                "grounding_policies": [GroundingPolicy.STRICT_GROUNDING],
                "reasoning_modes": [ReasoningMode.FAST_DIRECT],
                "persona_postures": [PersonaPosture.RESEARCH_ANALYST],
                "output_styles": [OutputStyle.EVIDENCE_CITED_REPORT],
            })
        elif best_cluster == "fact_lookup_general" and not has_doc:
            _apply_dim_preset(kwargs, {
                "cognitive_goal": CognitiveGoal.FACT_LOOKUP,
                "knowledge_sources": [KnowledgeSource.PARAMETRIC_PRIMARY],
                "grounding_policies": [GroundingPolicy.PARAMETRIC_ONLY],
                "reasoning_modes": [ReasoningMode.FAST_DIRECT],
                "persona_postures": [PersonaPosture.DIRECT_CONCISE],
                "output_styles": [OutputStyle.SHORT_DIRECT],
            })
        elif best_cluster == "synthesize_research":
            _apply_dim_preset(kwargs, {
                "cognitive_goal": CognitiveGoal.SYNTHESIZE_RESEARCH,
                "secondary_goals": [CognitiveGoal.COMPARE_EVALUATE] if has_compare_cue else [],
                "knowledge_sources": [KnowledgeSource.HYBRID_WEB_INTERNAL if has_doc else KnowledgeSource.LIVE_WEB],
                "grounding_policies": [GroundingPolicy.STRICT_GROUNDING if has_doc else GroundingPolicy.ENRICHMENT_BLEND],
                "reasoning_modes": [ReasoningMode.DEEP_REASONING],
                "ambiguity_policy": AmbiguityPolicy.STATE_ASSUMPTIONS_AND_ANSWER,
                "persona_postures": [PersonaPosture.RESEARCH_ANALYST],
                "output_styles": [OutputStyle.EVIDENCE_CITED_REPORT] + ([OutputStyle.COMPARISON_TABLE] if has_compare_cue else []),
            })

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
    return {"cognitive_goal": goal_probs, "comparison_cluster": comparison_scores}, dims, float(best_score)


class Stage1SemanticRouter:
    """
    Stage 1 Calibrated Embedding Router.

    Supports:
      1. Optional Aurelio `semantic-router` (`FastEmbed` + `BM25Encoder`) when
         `ENABLE_AURELIO_ROUTER=true`.
      2. Default hybrid `paraphrase-MiniLM-L3-v2` + calibrated TF-IDF router and
         14-cluster 5D semantic matcher (`hybrid_minilm_tfidf`), degrading cleanly
         to TF-IDF only (`calibrated_tfidf_fallback`) when neural embeddings are disabled/offline.
    """

    def __init__(self, dense_encoder: Optional[Any] = None) -> None:
        self._lock = threading.Lock()
        self._initialized = False
        self._backend_name = "uninitialized"
        self._sr_router: Any = None
        self._dense_encoder = dense_encoder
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

            # Always fit hybrid (MiniLM + TF-IDF) route & 14-cluster 5D comparison scorers
            self._fallback.fit(dense_encoder=self._dense_encoder)
            self._comparison_index.fit(dense_encoder=self._dense_encoder)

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
                        "Stage 1 semantic-router/FastEmbed unavailable (%s); using local hybrid fallback.",
                        exc,
                    )

            self._backend_name = (
                "hybrid_minilm_tfidf" if self._fallback.has_dense else "calibrated_tfidf_fallback"
            )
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
        # Encode query once via shared MiniLM when either hybrid route or comparison index uses dense vectors
        dense_vec: Optional[np.ndarray] = None
        if self._fallback.has_dense or self._comparison_index.has_dense:
            enc = _encode_dense_texts([query], dense_encoder=self._dense_encoder)
            if enc is not None and len(enc) > 0:
                dense_vec = enc[0]

        local_backend = (
            "hybrid_minilm_tfidf" if (self._fallback.has_dense and dense_vec is not None) else "calibrated_tfidf_fallback"
        )
        if self._sr_router is not None:
            try:
                probs = self._score_via_semantic_router(query)
                backend = self._backend_name
            except Exception as exc:
                logger.warning("Stage 1 semantic-router scoring error (%s); falling back.", exc)
                probs = self._fallback.score(query, dense_vec=dense_vec, dense_encoder=self._dense_encoder)
                backend = local_backend
        else:
            probs = self._fallback.score(query, dense_vec=dense_vec, dense_encoder=self._dense_encoder)
            backend = local_backend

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

        comparison_scores = self._comparison_index.score(
            query, dense_vec=dense_vec, dense_encoder=self._dense_encoder
        )
        dim_probs, s1_dims, best_cluster_score = _build_stage1_dimensions(
            comparison_scores, top_route, has_doc=has_doc, query=query
        )

        has_fresh_cue = bool(_S1_FRESH_TEMPORAL_RE.search(query or ""))

        # Hybrid MiniLM + TF-IDF and calibrated TF-IDF fallback distribute softmax mass over 7+1 classes.
        # Protect graph_rag vs local_rag/deep_research by keeping full threshold unless it is an unambiguous
        # capability route; also require confident 5D cluster score (>= 0.24) and no unresolved temporal blend
        # before allowing Stage 1 early-exit.
        if backend in ("hybrid_minilm_tfidf", "calibrated_tfidf_fallback"):
            if top_route in ("direct", "creative_chat", "code_agent", "web_search"):
                cap_cutoff = 0.65 if (backend == "hybrid_minilm_tfidf" and margin >= 0.30) else 0.70
                eff_threshold = min(Config.ROUTER_STAGE1_THRESHOLD, cap_cutoff)
            else:
                eff_threshold = Config.ROUTER_STAGE1_THRESHOLD
        else:
            eff_threshold = Config.ROUTER_STAGE1_THRESHOLD

        early_exit = (
            top_route is not None
            and top_prob >= eff_threshold
            and margin >= Config.ROUTER_STAGE1_MARGIN
            and best_cluster_score >= STAGE1_CLUSTER_CONFIDENCE_THRESHOLD
            and not (has_fresh_cue and top_route in ("direct", "creative_chat", "code_agent"))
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
