"""
SHA-256 Multi-Layer Cache Engine for DualMind.

Implements four coordinated, thread-safe caches using deterministic SHA-256 keys:
  1. EmbeddingCache  — content-addressed query & chunk embedding vectors.
  2. DirectCache     — exact query/parameters/document-version response cache.
  3. SemanticCache   — partition-isolated cosine similarity cache with numeric guards.
  4. RetrievalCache  — deep-copied raw retrieval cache (Closed RAG, GraphRAG, Full Doc, Web).
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Generic, List, Optional, Sequence, Tuple, TypeVar

import numpy as np

from .config import Config

T = TypeVar("T")

_WS_RE = re.compile(r"\s+")
_NUM_TOKEN_RE = re.compile(r"\$?\d+(?:[.,:/-]\d+)*%?")
_DEICTIC_REF_RE = re.compile(
    r"\b(it|its|that|this|those|these|they|them|their|above|previous|former|latter|same)\b",
    re.IGNORECASE,
)


def normalize_query_text(text: Optional[str]) -> str:
    """Normalize query text for deterministic SHA-256 keying."""
    return _WS_RE.sub(" ", (text or "").strip().lower())


def clean_embedding_text(text: Optional[str]) -> str:
    """Whitespace-normalize text while preserving casing/punctuation for embeddings."""
    return _WS_RE.sub(" ", (text or "").replace("\n", " ").strip())


def sha256_hex(*parts: Any) -> str:
    """Compute a collision-safe SHA-256 hex digest over arbitrary structured parts."""
    encoded_parts: List[str] = []
    for part in parts:
        if part is None:
            encoded_parts.append("")
        elif isinstance(part, str):
            encoded_parts.append(part)
        elif isinstance(part, (int, float, bool)):
            encoded_parts.append(str(part))
        else:
            encoded_parts.append(json.dumps(part, sort_keys=True, default=str))
    payload = "\x1f".join(encoded_parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _extract_numeric_tokens(text: str) -> Tuple[str, ...]:
    """Extract numeric/date/price tokens so semantic cache never swaps distinct numbers."""
    return tuple(sorted(_NUM_TOKEN_RE.findall((text or "").lower())))


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


@dataclass
class _CacheRecord(Generic[T]):
    value: T
    created_at: float
    meta: Dict[str, Any]


class _Sha256LRUTTLCache(Generic[T]):
    """Thread-safe bounded LRU + TTL cache keyed by SHA-256 hex strings."""

    def __init__(self, max_size: int, ttl_seconds: int) -> None:
        self.max_size = max(1, int(max_size))
        self.ttl_seconds = max(1, int(ttl_seconds))
        self._lock = threading.RLock()
        self._entries: "OrderedDict[str, _CacheRecord[T]]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    def _is_expired(self, rec: _CacheRecord[T], now: float) -> bool:
        return (now - rec.created_at) >= self.ttl_seconds

    def get(self, key: str, *, record_miss: bool = True) -> Optional[T]:
        now = time.monotonic()
        with self._lock:
            rec = self._entries.get(key)
            if rec is None:
                if record_miss:
                    self.misses += 1
                return None
            if self._is_expired(rec, now):
                del self._entries[key]
                if record_miss:
                    self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return rec.value

    def set(self, key: str, value: T, **meta: Any) -> None:
        now = time.monotonic()
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
            self._entries[key] = _CacheRecord(value=value, created_at=now, meta=meta)
            while len(self._entries) > self.max_size:
                self._entries.popitem(last=False)

    def delete_matching(self, predicate: Callable[[str, _CacheRecord[T]], bool]) -> int:
        with self._lock:
            to_delete = [k for k, rec in self._entries.items() if predicate(k, rec)]
            for k in to_delete:
                del self._entries[k]
            return len(to_delete)

    def items_snapshot(self) -> List[Tuple[str, _CacheRecord[T]]]:
        now = time.monotonic()
        with self._lock:
            expired = [k for k, rec in self._entries.items() if self._is_expired(rec, now)]
            for k in expired:
                del self._entries[k]
            return list(self._entries.items())

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.hits = 0
            self.misses = 0

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total = self.hits + self.misses
            return {
                "size": len(self._entries),
                "max_size": self.max_size,
                "ttl_seconds": self.ttl_seconds,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total else 0.0,
            }


class EmbeddingCache:
    """SHA-256 content-addressed cache for query and document chunk embeddings."""

    def __init__(self, max_size: int = 2048, ttl_seconds: int = 3600) -> None:
        self._store: _Sha256LRUTTLCache[Tuple[float, ...]] = _Sha256LRUTTLCache(
            max_size=max_size, ttl_seconds=ttl_seconds
        )

    @staticmethod
    def build_key(text: str, model_name: str, dim: int) -> str:
        return sha256_hex("embedding", model_name, dim, clean_embedding_text(text))

    def get(self, text: str, model_name: str, dim: int) -> Optional[List[float]]:
        cleaned = clean_embedding_text(text)
        if not cleaned:
            return None
        vec = self._store.get(self.build_key(cleaned, model_name, dim))
        return list(vec) if vec is not None else None

    def set(self, text: str, model_name: str, dim: int, embedding: Sequence[float]) -> None:
        cleaned = clean_embedding_text(text)
        if not cleaned or not embedding:
            return
        self._store.set(self.build_key(cleaned, model_name, dim), tuple(float(x) for x in embedding))

    def get_or_compute(
        self,
        text: str,
        model_name: str,
        dim: int,
        compute_fn: Callable[[str], Optional[Sequence[float]]],
    ) -> Optional[List[float]]:
        cleaned = clean_embedding_text(text)
        if not cleaned:
            return None
        key = self.build_key(cleaned, model_name, dim)
        cached = self._store.get(key)
        if cached is not None:
            return list(cached)
        vec = compute_fn(cleaned)
        if vec is not None and len(vec) > 0:
            vec_tuple = tuple(float(x) for x in vec)
            self._store.set(key, vec_tuple)
            return list(vec_tuple)
        return None

    def get_many_or_compute(
        self,
        texts: Sequence[str],
        model_name: str,
        dim: int,
        batch_compute_fn: Callable[[List[str]], List[Sequence[float]]],
    ) -> List[List[float]]:
        """Batch-resolve embeddings while caching each text by SHA-256 individually."""
        results: List[Optional[List[float]]] = [None] * len(texts)
        missing_indices: List[int] = []
        missing_texts: List[str] = []

        for idx, raw in enumerate(texts):
            cleaned = clean_embedding_text(raw)
            if not cleaned:
                results[idx] = [0.0] * dim
                continue
            cached = self._store.get(self.build_key(cleaned, model_name, dim))
            if cached is not None:
                results[idx] = list(cached)
            else:
                missing_indices.append(idx)
                missing_texts.append(cleaned)

        if missing_texts:
            computed = batch_compute_fn(missing_texts)
            for idx, text_val, vec in zip(missing_indices, missing_texts, computed):
                vec_list = [float(x) for x in vec]
                self._store.set(self.build_key(text_val, model_name, dim), tuple(vec_list))
                results[idx] = vec_list

        return [r if r is not None else [0.0] * dim for r in results]

    def clear(self) -> None:
        self._store.clear()

    def stats(self) -> Dict[str, Any]:
        return self._store.stats()


class DirectCache:
    """SHA-256 exact-match response cache isolated by tenant, user, scope, model, and doc version."""

    def __init__(self, max_size: int = 256, ttl_seconds: int = 300) -> None:
        self._store: _Sha256LRUTTLCache[Dict[str, Any]] = _Sha256LRUTTLCache(
            max_size=max_size, ttl_seconds=ttl_seconds
        )

    @staticmethod
    def build_key(
        *,
        question: str,
        user_id: str,
        search_type: str,
        filename: Optional[str] = None,
        model: Optional[str] = None,
        tenant_id: Optional[str] = None,
        doc_version: int = 0,
        conversation_context: Optional[str] = None,
        intent: Optional[str] = None,
    ) -> str:
        ctx_sha = sha256_hex((conversation_context or "").strip()) if conversation_context else ""
        return sha256_hex(
            "direct",
            tenant_id or user_id,
            user_id,
            search_type or "hybrid",
            filename or "",
            model or "",
            doc_version,
            ctx_sha,
            intent or "",
            normalize_query_text(question),
        )

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        val = self._store.get(key)
        return copy.deepcopy(val) if val is not None else None

    def set(self, key: str, data: Dict[str, Any], *, user_id: str) -> None:
        self._store.set(key, copy.deepcopy(data), user_id=user_id)

    def invalidate_user(self, user_id: str) -> int:
        return self._store.delete_matching(lambda _k, rec: rec.meta.get("user_id") == user_id)

    def clear(self) -> None:
        self._store.clear()

    def stats(self) -> Dict[str, Any]:
        return self._store.stats()


@dataclass
class _SemanticEntry:
    partition_hash: str
    query_sha256: str
    embedding: Tuple[float, ...]
    numeric_tokens: Tuple[str, ...]
    response: Dict[str, Any]
    user_id: str


class SemanticCache:
    """
    Partitioned cosine-similarity response cache.

    Partitions are strictly isolated by SHA-256(tenant, user, search_type, filename,
    model, doc_version, context_sha256). Entries store numeric token fingerprints so
    structurally similar questions with different years/amounts/IDs never collide.
    """

    def __init__(
        self,
        max_size: int = 256,
        ttl_seconds: int = 300,
        threshold: float = 0.90,
    ) -> None:
        self._store: _Sha256LRUTTLCache[_SemanticEntry] = _Sha256LRUTTLCache(
            max_size=max_size, ttl_seconds=ttl_seconds
        )
        self.threshold = float(threshold)

    @staticmethod
    def build_partition_hash(
        *,
        user_id: str,
        search_type: str,
        filename: Optional[str] = None,
        model: Optional[str] = None,
        tenant_id: Optional[str] = None,
        doc_version: int = 0,
        conversation_context: Optional[str] = None,
    ) -> str:
        ctx_sha = sha256_hex((conversation_context or "").strip()) if conversation_context else ""
        return sha256_hex(
            "sem_partition",
            tenant_id or user_id,
            user_id,
            search_type or "hybrid",
            filename or "",
            model or "",
            doc_version,
            ctx_sha,
        )

    @staticmethod
    def is_eligible(
        *,
        question: str,
        incognito: bool,
        sub_intent: Optional[str] = None,
        conversation_context: Optional[str] = None,
    ) -> bool:
        if incognito or sub_intent in ("greeting", "meta_identity", "ats_resume", "clarify"):
            return False
        norm_q = normalize_query_text(question)
        if len(norm_q) < 12:
            return False
        if conversation_context and _DEICTIC_REF_RE.search(norm_q):
            return False
        return True

    def lookup(
        self,
        *,
        question: str,
        partition_hash: str,
        embed_fn: Callable[[str], Optional[Sequence[float]]],
        threshold: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        norm_q = normalize_query_text(question)
        if not norm_q:
            return None
        query_emb = embed_fn(norm_q)
        if query_emb is None or len(query_emb) == 0:
            self._store.misses += 1
            return None

        cutoff = self.threshold if threshold is None else float(threshold)
        q_nums = _extract_numeric_tokens(norm_q)
        best_key: Optional[str] = None
        best_entry: Optional[_SemanticEntry] = None
        best_sim = -1.0

        for key, rec in self._store.items_snapshot():
            entry = rec.value
            if entry.partition_hash != partition_hash:
                continue
            if entry.numeric_tokens != q_nums:
                continue
            sim = _cosine_similarity(query_emb, entry.embedding)
            if sim >= cutoff and sim > best_sim:
                best_sim = sim
                best_key = key
                best_entry = entry

        if best_key is not None and best_entry is not None:
            # Touch entry in OrderedDict to update LRU order + hit count
            _ = self._store.get(best_key, record_miss=False)
            resp = copy.deepcopy(best_entry.response)
            resp["_semantic_cache_similarity"] = round(best_sim, 4)
            resp["_semantic_cache_key"] = best_key
            return resp

        with self._store._lock:
            self._store.misses += 1
        return None

    def put(
        self,
        *,
        question: str,
        partition_hash: str,
        user_id: str,
        response: Dict[str, Any],
        embed_fn: Callable[[str], Optional[Sequence[float]]],
    ) -> Optional[str]:
        norm_q = normalize_query_text(question)
        if not norm_q:
            return None
        query_emb = embed_fn(norm_q)
        if query_emb is None or len(query_emb) == 0:
            return None
        query_sha = sha256_hex(norm_q)
        entry_key = sha256_hex("sem_entry", partition_hash, query_sha)
        entry = _SemanticEntry(
            partition_hash=partition_hash,
            query_sha256=query_sha,
            embedding=tuple(float(x) for x in query_emb),
            numeric_tokens=_extract_numeric_tokens(norm_q),
            response=copy.deepcopy(response),
            user_id=user_id,
        )
        self._store.set(entry_key, entry, user_id=user_id, partition_hash=partition_hash)
        return entry_key

    def invalidate_user(self, user_id: str) -> int:
        return self._store.delete_matching(lambda _k, rec: rec.meta.get("user_id") == user_id)

    def clear(self) -> None:
        self._store.clear()

    def stats(self) -> Dict[str, Any]:
        base = self._store.stats()
        base["threshold"] = self.threshold
        return base


class RetrievalCache:
    """
    SHA-256 cache for retrieved chunks/docs prior to LLM synthesis.

    Always returns deep copies so post-retrieval mutations (`extracted_score`,
    `source_type`, U-shaped reordering) never corrupt cached payloads.
    """

    def __init__(self, max_size: int = 512, ttl_seconds: int = 300) -> None:
        self._store: _Sha256LRUTTLCache[Any] = _Sha256LRUTTLCache(
            max_size=max_size, ttl_seconds=ttl_seconds
        )

    @staticmethod
    def build_key(
        *,
        retriever: str,
        query: str,
        user_id: Optional[str] = None,
        filename: Optional[str] = None,
        top_k: int = 5,
        doc_version: int = 0,
    ) -> str:
        if retriever == "open_web":
            return sha256_hex("ret", retriever, top_k, normalize_query_text(query))
        return sha256_hex(
            "ret",
            retriever,
            user_id or "",
            filename or "",
            top_k,
            doc_version,
            normalize_query_text(query),
        )

    def get(self, key: str) -> Optional[Any]:
        val = self._store.get(key)
        return copy.deepcopy(val) if val is not None else None

    def set(self, key: str, results: Any, *, user_id: Optional[str] = None) -> None:
        self._store.set(key, copy.deepcopy(results), user_id=user_id)

    def invalidate_user(self, user_id: str) -> int:
        return self._store.delete_matching(lambda _k, rec: rec.meta.get("user_id") == user_id)

    def clear(self) -> None:
        self._store.clear()

    def stats(self) -> Dict[str, Any]:
        return self._store.stats()


class DualMindCacheManager:
    """Coordinated manager for Direct, Semantic, Retrieval, and Embedding caches."""

    def __init__(self) -> None:
        self._version_lock = threading.RLock()
        self._user_versions: Dict[str, int] = {}

        self.embedding_cache = EmbeddingCache(
            max_size=Config.EMBEDDING_CACHE_MAX_SIZE,
            ttl_seconds=Config.EMBEDDING_CACHE_TTL_SECONDS,
        )
        self.direct_cache = DirectCache(
            max_size=Config.DIRECT_CACHE_MAX_SIZE,
            ttl_seconds=Config.DIRECT_CACHE_TTL_SECONDS,
        )
        self.semantic_cache = SemanticCache(
            max_size=Config.SEMANTIC_CACHE_MAX_SIZE,
            ttl_seconds=Config.SEMANTIC_CACHE_TTL_SECONDS,
            threshold=Config.SEMANTIC_CACHE_THRESHOLD,
        )
        self.retrieval_cache = RetrievalCache(
            max_size=Config.RETRIEVAL_CACHE_MAX_SIZE,
            ttl_seconds=Config.RETRIEVAL_CACHE_TTL_SECONDS,
        )

    def get_user_version(self, user_id: str) -> int:
        with self._version_lock:
            return self._user_versions.get(user_id or "", 0)

    def invalidate_user(self, user_id: str) -> Dict[str, int]:
        """Bump user doc/memory version and purge direct, semantic, and retrieval caches."""
        with self._version_lock:
            self._user_versions[user_id or ""] = self._user_versions.get(user_id or "", 0) + 1
        return {
            "direct_removed": self.direct_cache.invalidate_user(user_id),
            "semantic_removed": self.semantic_cache.invalidate_user(user_id),
            "retrieval_removed": self.retrieval_cache.invalidate_user(user_id),
        }

    def clear_all(self) -> None:
        with self._version_lock:
            self._user_versions.clear()
        self.direct_cache.clear()
        self.semantic_cache.clear()
        self.retrieval_cache.clear()
        self.embedding_cache.clear()

    def embed_for_cache(self, text: str) -> Optional[List[float]]:
        """Resolve query embeddings via SHA-256 EmbeddingCache using memory embedder."""
        from .memory.embeddings import embed_memory_text

        dim = Config.MEMORY_EMBEDDING_DIM
        return self.embedding_cache.get_or_compute(
            text,
            model_name="semantic_cache_384",
            dim=dim,
            compute_fn=lambda cleaned: embed_memory_text(cleaned, dim=dim),
        )

    def lookup_response(
        self,
        *,
        question: str,
        user_id: str,
        search_type: str,
        filename: Optional[str] = None,
        model: Optional[str] = None,
        tenant_id: Optional[str] = None,
        conversation_context: Optional[str] = None,
        intent: Optional[str] = None,
        sub_intent: Optional[str] = None,
        incognito: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], str]:
        """
        Check DirectCache first, then SemanticCache.

        Returns `(cached_payload, hit_type, direct_key)` where `hit_type` is
        `'direct'`, `'semantic'`, or `None`.
        """
        doc_ver = self.get_user_version(user_id)
        direct_key = self.direct_cache.build_key(
            question=question,
            user_id=user_id,
            search_type=search_type,
            filename=filename,
            model=model,
            tenant_id=tenant_id,
            doc_version=doc_ver,
            conversation_context=conversation_context,
            intent=intent,
        )
        if incognito or sub_intent in ("meta_identity", "ats_resume"):
            return None, None, direct_key

        direct_hit = self.direct_cache.get(direct_key)
        if direct_hit is not None:
            return direct_hit, "direct", direct_key

        if Config.SEMANTIC_CACHE_ENABLED and self.semantic_cache.is_eligible(
            question=question,
            incognito=incognito,
            sub_intent=sub_intent,
            conversation_context=conversation_context,
        ):
            partition_hash = self.semantic_cache.build_partition_hash(
                user_id=user_id,
                search_type=search_type,
                filename=filename,
                model=model,
                tenant_id=tenant_id,
                doc_version=doc_ver,
                conversation_context=conversation_context,
            )
            sem_hit = self.semantic_cache.lookup(
                question=question,
                partition_hash=partition_hash,
                embed_fn=self.embed_for_cache,
            )
            if sem_hit is not None:
                return sem_hit, "semantic", direct_key

        return None, None, direct_key

    def store_response(
        self,
        *,
        direct_key: str,
        question: str,
        user_id: str,
        search_type: str,
        filename: Optional[str] = None,
        model: Optional[str] = None,
        tenant_id: Optional[str] = None,
        conversation_context: Optional[str] = None,
        sub_intent: Optional[str] = None,
        incognito: bool = False,
        data: Dict[str, Any],
    ) -> None:
        if incognito:
            return
        if not data or (not str(data.get("answer") or "").strip() and not data.get("resume_analysis")):
            return
        self.direct_cache.set(direct_key, data, user_id=user_id)
        if Config.SEMANTIC_CACHE_ENABLED and self.semantic_cache.is_eligible(
            question=question,
            incognito=incognito,
            sub_intent=sub_intent,
            conversation_context=conversation_context,
        ):
            doc_ver = self.get_user_version(user_id)
            partition_hash = self.semantic_cache.build_partition_hash(
                user_id=user_id,
                search_type=search_type,
                filename=filename,
                model=model,
                tenant_id=tenant_id,
                doc_version=doc_ver,
                conversation_context=conversation_context,
            )
            self.semantic_cache.put(
                question=question,
                partition_hash=partition_hash,
                user_id=user_id,
                response=data,
                embed_fn=self.embed_for_cache,
            )

    def cached_retrieve(
        self,
        *,
        retriever: str,
        query: str,
        fetch_fn: Callable[[], Any],
        user_id: Optional[str] = None,
        filename: Optional[str] = None,
        top_k: int = 5,
        incognito: bool = False,
    ) -> Tuple[Any, bool]:
        """Look up or execute a retrieval call, caching results by SHA-256."""
        if incognito:
            return fetch_fn(), False
        doc_ver = self.get_user_version(user_id or "") if retriever != "open_web" else 0
        key = self.retrieval_cache.build_key(
            retriever=retriever,
            query=query,
            user_id=user_id,
            filename=filename,
            top_k=top_k,
            doc_version=doc_ver,
        )
        cached = self.retrieval_cache.get(key)
        if cached is not None:
            return cached, True
        fresh = fetch_fn()
        if fresh:
            self.retrieval_cache.set(
                key,
                fresh,
                user_id=user_id if retriever != "open_web" else None,
            )
        return copy.deepcopy(fresh), False

    def stats(self) -> Dict[str, Any]:
        return {
            "direct": self.direct_cache.stats(),
            "semantic": self.semantic_cache.stats(),
            "retrieval": self.retrieval_cache.stats(),
            "embedding": self.embedding_cache.stats(),
            "active_user_versions": len(self._user_versions),
        }


_cache_lock = threading.Lock()
_cache_manager: Optional[DualMindCacheManager] = None


def get_cache_manager() -> DualMindCacheManager:
    """Return the process-wide DualMindCacheManager singleton."""
    global _cache_manager
    with _cache_lock:
        if _cache_manager is None:
            _cache_manager = DualMindCacheManager()
        return _cache_manager
