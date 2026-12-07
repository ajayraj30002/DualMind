"""
Shared 384-dim Memory Embeddings and Deterministic Token Counter.
Reuses DualMind's local `paraphrase-MiniLM-L3-v2` model without extra RAM.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
from typing import List, Optional

import numpy as np

from ..config import Config

_TOKEN_CHUNK_RE = re.compile(r"\w+|[^\w\s]")


def count_tokens(text: Optional[str]) -> int:
    """Deterministic subword token estimator (~4 chars/token aligned with word boundaries)."""
    if not text:
        return 0
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        pieces = _TOKEN_CHUNK_RE.findall(text)
        return max(len(pieces), math.ceil(len(text) / 4))


def _deterministic_hash_embed(text: str, dim: int = 384) -> List[float]:
    """Offline fallback 384-dim unit vector using token + char trigram hashing."""
    vec = np.zeros(dim, dtype=np.float32)
    norm_t = re.sub(r"[^a-z0-9_]+", " ", (text or "").lower()).strip()
    tokens = norm_t.split()
    grams: List[str] = list(tokens)
    for tok in tokens:
        padded = f"^{tok}$"
        grams.extend(padded[i : i + 3] for i in range(max(len(padded) - 2, 1)))
    for g in grams:
        digest = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest, "little") % dim
        vec[idx] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec.tolist()


def _compute_memory_embedding(cleaned: str, target_dim: int, use_neural: bool) -> List[float]:
    if use_neural:
        try:
            from ..vector_store import _get_embedding_model

            model = _get_embedding_model()
            arr = np.asarray(model.encode(cleaned), dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm > 0.0:
                arr /= norm
            if arr.shape[0] == target_dim:
                return arr.tolist()
        except Exception:
            pass
    return _deterministic_hash_embed(cleaned, dim=target_dim)


def embed_memory_text(text: str, dim: Optional[int] = None) -> List[float]:
    """Generate a SHA-256-cached normalized embedding vector (384-dim default)."""
    target_dim = dim or Config.MEMORY_EMBEDDING_DIM
    cleaned = (text or "").replace("\n", " ").strip()
    if not cleaned:
        return [0.0] * target_dim

    use_neural = os.getenv("DISABLE_NEURAL_MEMORY_EMBED", "false").lower() != "true"
    model_tag = "memory:neural" if use_neural else "memory:hash"

    from ..cache import get_cache_manager

    cached_vec = get_cache_manager().embedding_cache.get_or_compute(
        cleaned,
        model_name=model_tag,
        dim=target_dim,
        compute_fn=lambda txt: _compute_memory_embedding(txt, target_dim, use_neural),
    )
    return cached_vec if cached_vec is not None else [0.0] * target_dim


def cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))
