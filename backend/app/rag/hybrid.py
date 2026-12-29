import asyncio
import hashlib
import inspect
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, AsyncGenerator
from urllib.parse import urlparse

import httpx

try:
    from .closed_domain import search_closed_domain
except ImportError:
    from ..vector_store import search_similar_chunks
    def search_closed_domain(question: str, user_id: str, top_k: int = 5, filename: Optional[str] = None):
        return search_similar_chunks(question, user_id, top_k=top_k, filename=filename)

try:
    from .open_domain import search_open_domain
except ImportError:
    def search_open_domain(question: str, top_k: int = 3):
        return []

try:
    from .exa_domain import search_exa_domain
except ImportError:
    def search_exa_domain(query: str, top_k: int = 6, **_kwargs):
        return []

try:
    from .closed_domain import supabase as closed_supabase
except ImportError:
    closed_supabase = None

from .dag_executor import execute_dag_retrieval
from .graph_rag import search_graph_rag
from .prompts import (
    CONVERSATIONAL_CLOSING_RULE,
    DUALMIND_CORE_PERSONA,
    DUALMIND_IDENTITY,
    build_conversational_prompts,
    build_full_document_prompts,
    build_identity_prompts,
    build_large_report_synthesis_prompts,
    build_rag_prompts,
    build_section_extract_prompt,
    resolve_intent_style,
)
from ..config import Config, sanitize_error_message
from ..services.library_service import detect_requested_artifact_spec
try:
    from ..vector_store import expand_chunk_neighbors, fetch_document_chunks_preview
except ImportError:
    def expand_chunk_neighbors(results: List[Dict[str, Any]], *_args, **_kwargs) -> List[Dict[str, Any]]:
        return results

    def fetch_document_chunks_preview(_user_id: str, _filename: str, _limit: int = 10) -> List[Dict[str, Any]]:
        return []

def _normalize_gemini_model(model: Optional[str]) -> str:
    """Map user/internal model string to an active Gemini model ID (auto-upgrading retired 1.5 aliases)."""
    if not model or model.lower() == "auto":
        return "gemini-2.5-flash"
    m = model.strip()
    if m.startswith("models/"):
        m = m[len("models/"):]
    low = m.lower()
    if low.startswith("gemini-") and any(v in low for v in ("3.5-", "3-", "2.5-", "2.0-")):
        return m
    if "1.5-pro" in low or "pro" in low or "reasoning" in low:
        return "gemini-2.5-pro"
    if "lite" in low or "instant" in low:
        return "gemini-2.5-flash-lite"
    if "1.5-flash" in low or "flash" in low:
        return "gemini-2.5-flash"
    if low.startswith("gemini-"):
        return m
    return "gemini-2.5-flash"


_last_llm_error: str = ""
_cached_gemini_models: List[str] = []
_cached_gemini_models_time: float = 0.0
_REJECTED_GEMINI_MODELS: set[str] = set()
_EXCLUDED_DYNAMIC_PATTERNS = (
    "embedding", "embed", "aqa", "imagen", "image", "tts", "audio", "whisper",
    "transcribe", "guard", "moderation", "vision", "robotics", "computer-use",
    "live", "exp", "latest", "gemini-1.", "carbon", "deep-research", "think",
    "learnlm", "nano", "gemma", "customtools", "omni", "argon", "neon",
    "helium", "hydrogen",
)
_PREFERRED_GEMINI_ORDER = [
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.5-pro",
    "gemini-3-flash",
    "gemini-3-flash-lite",
    "gemini-3-pro",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
]
_VERSION_SORT_RE = re.compile(r"gemini-(\d+)(?:\.(\d+))?", re.IGNORECASE)
_REPLACEMENT_MODEL_RE = re.compile(
    r"(?:to\s+use|switch\s+to|try)\s+(?:models/)?(gemini-[a-zA-Z0-9._-]+)",
    re.IGNORECASE,
)


def _dynamic_model_sort_key(model_id: str) -> tuple:
    m = _VERSION_SORT_RE.search(model_id or "")
    maj = int(m.group(1)) if m else 0
    min_v = int(m.group(2) or 0) if m else 0
    low = (model_id or "").lower()
    is_ga = 0 if "preview" in low else 1
    quota_friendly = 1
    if getattr(Config, "GEMINI_TIER_MODE", "free") == "free" and "flash" in low and "lite" not in low:
        if "preview" in low or maj > 3 or (maj == 3 and (min_v >= 6 or min_v == 0)):
            quota_friendly = 0
    tier = 3 if ("flash" in low and "lite" not in low) else (2 if "lite" in low else (1 if "pro" in low else 0))
    return (quota_friendly, is_ga, maj, min_v, tier)


def _extract_replacement_gemini_model(err_msg: str, failing_model: str) -> Optional[str]:
    if not err_msg:
        return None
    m = _REPLACEMENT_MODEL_RE.search(err_msg)
    if m:
        cand = m.group(1).strip().rstrip(".,;)")
        if cand and cand != failing_model:
            return cand
    for cand in re.findall(r"models/(gemini-[a-zA-Z0-9._-]+)", err_msg, re.IGNORECASE):
        cand_clean = cand.strip().rstrip(".,;)")
        if cand_clean and cand_clean != failing_model:
            return cand_clean
    return None


def _is_unavailable_model_error(status_code: int, err_msg: str) -> bool:
    if status_code == 404:
        return True
    low = (err_msg or "").lower()
    return any(
        marker in low
        for marker in (
            "no longer available",
            "not found",
            "not supported",
            "deprecated",
            "update your code",
            "does not exist",
        )
    )


def _record_rejected_gemini_model(
    target_model: str,
    err_msg: str,
    api_key: str,
    candidate_models: List[str],
    insert_pos: int,
    refreshed_flag: List[bool],
) -> None:
    """Blacklist a rejected model, promote Google's suggested replacement, and discover active models."""
    global _cached_gemini_models
    _REJECTED_GEMINI_MODELS.add(target_model)
    _cached_gemini_models = [m for m in _cached_gemini_models if m != target_model]

    repl = _extract_replacement_gemini_model(err_msg, target_model)
    try:
        from ..services.model_service import model_service
        model_service.mark_model_unavailable(target_model, replacement=repl)
    except Exception:
        pass

    inserted = 0
    if repl and repl not in _REJECTED_GEMINI_MODELS and repl not in candidate_models:
        candidate_models.insert(insert_pos, repl)
        inserted += 1

    if not refreshed_flag[0]:
        refreshed_flag[0] = True
        discovered = _get_dynamic_gemini_models(api_key, force_refresh=True)
        for d in discovered:
            if d not in _REJECTED_GEMINI_MODELS and d not in candidate_models:
                candidate_models.insert(insert_pos + inserted, d)
                inserted += 1
                if inserted >= 4:
                    break


def _get_dynamic_gemini_models(api_key: str, force_refresh: bool = False) -> List[str]:
    """Query Google AI Studio to discover which chat models are active and permitted for this API key."""
    global _cached_gemini_models, _cached_gemini_models_time
    now = time.time()
    if not force_refresh and _cached_gemini_models and (now - _cached_gemini_models_time < 300):
        return [m for m in _cached_gemini_models if m not in _REJECTED_GEMINI_MODELS]

    discovered: List[str] = []
    gemma_discovered: List[str] = []
    try:
        url = "https://generativelanguage.googleapis.com/v1beta/models"
        with httpx.Client(timeout=8.0) as client:
            resp = client.get(url, headers={"x-goog-api-key": api_key})
            if resp.status_code == 200:
                data = resp.json()
                for m in data.get("models", []):
                    name = m.get("name", "")
                    methods = m.get("supportedGenerationMethods", [])
                    if "generateContent" in methods:
                        m_id = name[len("models/"):] if name.startswith("models/") else name
                        low_id = m_id.lower()
                        if "gemma-3" in low_id and "-it" in low_id and m_id not in _REJECTED_GEMINI_MODELS:
                            gemma_discovered.append(m_id)
                            continue
                        if (
                            "gemini" in low_id
                            and m_id not in _REJECTED_GEMINI_MODELS
                            and not any(x in low_id for x in _EXCLUDED_DYNAMIC_PATTERNS)
                            and not re.search(r"-(\d{3}|\d{2}-\d{2})$", m_id)
                        ):
                            discovered.append(m_id)
    except Exception as e:
        print(f"Warning: Dynamic Gemini models discovery error: {sanitize_error_message(e)}")

    discovered_sorted = sorted(set(discovered), key=_dynamic_model_sort_key, reverse=True)
    ordered: List[str] = list(discovered_sorted)
    for p in _PREFERRED_GEMINI_ORDER:
        if p in discovered and p not in ordered:
            ordered.append(p)

    if gemma_discovered:
        def _gemma_size(gid: str) -> tuple:
            m = re.search(r"-(\d+)b", gid, re.IGNORECASE)
            return (int(m.group(1)) if m else 0, gid)

        gemma_sorted = sorted(set(gemma_discovered), key=_gemma_size, reverse=True)
        try:
            from ..services.model_service import model_service
            if not model_service._gemma_fallbacks:
                model_service._gemma_fallbacks = list(gemma_sorted)
        except Exception:
            pass
        if getattr(Config, "GEMINI_TIER_MODE", "free") == "free":
            for gm in gemma_sorted:
                if gm not in ordered:
                    ordered.append(gm)

    fallback = [m for m in ordered if m not in _REJECTED_GEMINI_MODELS]
    if not fallback:
        fallback = [m for m in ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro"] if m not in _REJECTED_GEMINI_MODELS]
    if ordered:
        _cached_gemini_models = fallback
        _cached_gemini_models_time = now
    return fallback


_CANONICAL_GEMINI_GA = (
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.5-pro",
    "gemini-3-flash",
    "gemini-3-flash-lite",
    "gemini-3-pro",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
)

def _build_gemini_candidates(requested_model: Optional[str], api_key: str, max_candidates: int = 8) -> List[str]:
    """
    Build an ordered list of active, verified Gemini (and Free-Tier Gemma safety-net) models:
      1. Healthy models with available soft RPM/RPD quota first
      2. Near-quota models next (pre-emptive fallback already prefers healthier siblings)
      3. Rate-limited / cooled models pushed to the end as last resort
    """
    clean_model = _normalize_gemini_model(requested_model)
    model_svc = None
    try:
        from ..services.model_service import model_service
        model_svc = model_service
        if clean_model in model_svc._model_replacements:
            clean_model = model_svc._model_replacements[clean_model]
    except Exception:
        model_svc = None

    def _order_by_health(cands: List[str], use_model_svc_filters: bool = True) -> List[str]:
        seen: List[str] = []
        for m in cands:
            if m and m != "auto" and m not in seen:
                if use_model_svc_filters and (m in _REJECTED_GEMINI_MODELS or (model_svc and m in model_svc._unavailable_models)):
                    continue
                seen.append(m)
        if not use_model_svc_filters or not model_svc:
            return seen[:max_candidates]
        healthy = [m for m in seen if not model_svc.is_model_deprioritized(m)]
        near_quota = [m for m in seen if model_svc.is_model_near_quota(m) and not model_svc.is_model_in_cooldown(m)]
        cooled = [m for m in seen if model_svc.is_model_in_cooldown(m)]
        return (healthy + near_quota + cooled)[:max_candidates]

    verified_ids: List[str] = []
    if not _cached_gemini_models and model_svc is not None:
        try:
            if model_svc._cached_models:
                available = [
                    m["id"]
                    for m in model_svc._cached_models
                    if m.get("id")
                    and m["id"] != "auto"
                    and m["id"] not in _REJECTED_GEMINI_MODELS
                    and m["id"] not in model_svc._unavailable_models
                ]
                all_pool_members = {p for lst in model_svc._bucket_pools.values() for p in lst}
                if available and all(a in all_pool_members for a in available):
                    verified_ids = model_svc.get_fallback_cascade(
                        primary_model=clean_model,
                        max_candidates=max_candidates,
                    )
                else:
                    verified_ids = available
        except Exception:
            verified_ids = []

    if verified_ids:
        candidates: List[str] = []
        if clean_model in verified_ids:
            candidates.append(clean_model)
        for m in verified_ids:
            if m not in candidates:
                candidates.append(m)
        return _order_by_health(candidates, use_model_svc_filters=True)

    # Standalone fast-path when model_service catalog has not been loaded yet
    if not _cached_gemini_models and clean_model in _CANONICAL_GEMINI_GA and clean_model not in _REJECTED_GEMINI_MODELS:
        candidates = [clean_model]
        for m in ("gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.5-pro"):
            if m not in candidates and m not in _REJECTED_GEMINI_MODELS:
                candidates.append(m)
        ordered = _order_by_health(candidates, use_model_svc_filters=True)
        return ordered or candidates[:max_candidates]

    active_models = _get_dynamic_gemini_models(api_key)
    candidates = []
    if clean_model in active_models and clean_model not in _REJECTED_GEMINI_MODELS:
        candidates.append(clean_model)
    for m in active_models:
        if m not in candidates and m not in _REJECTED_GEMINI_MODELS:
            candidates.append(m)
    if not candidates:
        candidates = [clean_model] if clean_model not in _REJECTED_GEMINI_MODELS else ["gemini-3.5-flash-lite", "gemini-2.5-flash"]
        return candidates[:max_candidates]
    return _order_by_health(candidates, use_model_svc_filters=True)


def _extract_google_error(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, list) and data:
            data = data[0]
        if isinstance(data, dict):
            err = data.get("error", {})
            if isinstance(err, dict):
                msg = err.get("message")
                if msg:
                    return msg
                details = err.get("details", [])
                if details and isinstance(details, list) and isinstance(details[0], dict) and "message" in details[0]:
                    return details[0]["message"]
            elif isinstance(err, str):
                return err
    except Exception:
        pass
    return resp.text[:200]


_shared_httpx_client: Optional[httpx.Client] = None
_loop_async_clients: Dict[int, httpx.AsyncClient] = {}

def _get_httpx_client() -> httpx.Client:
    global _shared_httpx_client
    if _shared_httpx_client is None or _shared_httpx_client.is_closed:
        _shared_httpx_client = httpx.Client(
            timeout=httpx.Timeout(connect=6.0, read=20.0, write=10.0, pool=6.0),
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=20, keepalive_expiry=60.0),
        )
    return _shared_httpx_client


def _get_async_httpx_client() -> httpx.AsyncClient:
    """Return a loop-scoped keep-alive AsyncClient so TLS connections are reused in production."""
    loop = asyncio.get_running_loop()
    key = id(loop)
    client = _loop_async_clients.get(key)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=6.0, read=15.0, write=10.0, pool=6.0),
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=20, keepalive_expiry=60.0),
        )
        _loop_async_clients[key] = client
    return client


def _generation_config(
    target_model: str,
    temperature: float,
    max_tokens: int,
    allow_thinking_cfg: bool = True,
) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "temperature": float(temperature),
        "maxOutputTokens": int(max_tokens),
    }
    low_model = (target_model or "").lower()
    if not allow_thinking_cfg or "gemma" in low_model:
        return cfg
    # Minimize/disable hidden thinking tokens across Gemini 2.5+ / 3.x / 4.x models so every response streams fast
    if any(v in low_model for v in ("2.5-", "3.", "3-", "4.", "4-")):
        if "pro" in low_model:
            cfg["thinkingConfig"] = {"thinkingBudget": 128}
        else:
            cfg["thinkingConfig"] = {"thinkingBudget": 0}
    return cfg


def _build_native_gemini_payload(
    target_model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    allow_thinking_cfg: bool = True,
) -> Dict[str, Any]:
    """Build native REST JSON body; folds system_prompt into user text for Gemma models."""
    is_gemma = "gemma" in (target_model or "").lower()
    effective_user = (
        f"[System Instructions]\n{system_prompt}\n\n{user_prompt}"
        if (is_gemma and system_prompt)
        else user_prompt
    )
    body: Dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": effective_user}]}],
        "generationConfig": _generation_config(
            target_model, temperature, max_tokens, allow_thinking_cfg=allow_thinking_cfg
        ),
    }
    if system_prompt and not is_gemma:
        body["system_instruction"] = {"parts": [{"text": system_prompt}]}
    return body


_ZONE_B_CACHE: Dict[str, tuple[float, str]] = {}
_ZONE_B_TTL_SECONDS = 300.0


def _load_cached_zone_b(
    memory_store: Any,
    tenant_id: str,
    user_id: str,
    conversation_id: str,
    workspace_id: Optional[str],
) -> str:
    cache_key = f"{tenant_id}:{user_id}:{conversation_id}:{workspace_id or ''}"
    now = time.time()
    cached = _ZONE_B_CACHE.get(cache_key)
    if cached and (now - cached[0] < _ZONE_B_TTL_SECONDS):
        return cached[1]
    from ..memory.context_assembler import ContextAssembler
    diary_text = ContextAssembler(store=memory_store).load_or_freeze_zone_b(
        tenant_id, user_id, conversation_id, workspace_id
    )
    _ZONE_B_CACHE[cache_key] = (now, diary_text)
    return diary_text


def _append_cached_zone_b(
    system_prompt: str,
    *,
    tenant_id: Optional[str],
    user_id: str,
    conversation_id: Optional[str],
    workspace_id: Optional[str],
    incognito: bool,
) -> str:
    """Attach frozen Zone B Memory Diary from cache onto system_prompt when non-incognito."""
    if not conversation_id or incognito:
        return system_prompt
    try:
        eff_tenant = tenant_id or user_id
        zone_b_key = f"{eff_tenant}:{user_id}:{conversation_id}:{workspace_id or ''}"
        if zone_b_key in _ZONE_B_CACHE:
            diary_text = _ZONE_B_CACHE[zone_b_key][1]
            if diary_text:
                return f"{system_prompt}\n\n=== MEMORY DIARY (ZONE B — PINNED CORE MEMORY) ===\n{diary_text}"
    except Exception:
        pass
    return system_prompt

def _call_gemini_api(
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    max_tokens: int = 1500,
    api_key: Optional[str] = None,
) -> Optional[str]:
    """
    Call Google Gemini API using httpx with persistent connection pooling and multi-endpoint resilience:
      Tier 1: Native Gemini REST endpoint (/v1beta/models/<model>:generateContent)
              with structured system_instruction and x-goog-api-key header
      Tier 2: OpenAI-compatible endpoint (/v1beta/openai/chat/completions)
      Tier 3: Native Gemini REST endpoint with combined prompt fallback
    """
    global _last_llm_error
    key = api_key or Config.get_gemini_key() or Config.GEMINI_API_KEY
    if not key:
        _last_llm_error = "No Gemini API key found. Please set GEMINI_API_KEY or gemini_key in Render environment variables."
        return None

    candidate_models = _build_gemini_candidates(model, key)
    client = _get_httpx_client()
    primary_err = ""
    last_err = ""
    refreshed_dynamic = [False]

    def _record_err(target_m: str, msg: str) -> None:
        nonlocal primary_err, last_err
        clean_msg = sanitize_error_message(msg)
        last_err = clean_msg
        if not primary_err:
            primary_err = f"[{target_m}] {clean_msg}"

    idx = 0
    while idx < len(candidate_models):
        target_model = candidate_models[idx]
        idx += 1
        model_unavailable = False
        rate_limited_skip = False

        # ── Tier 1: Native Gemini REST endpoint (v1beta generateContent) ──
        try:
            from ..services.model_service import model_service
            model_service.record_model_request(target_model)
        except Exception:
            pass
        for allow_tc in (True, False):
            try:
                url_native = f"https://generativelanguage.googleapis.com/v1beta/models/{target_model}:generateContent"
                headers = {
                    "Content-Type": "application/json",
                    "x-goog-api-key": key,
                }
                native_body = _build_native_gemini_payload(
                    target_model, system_prompt, user_prompt, temperature, max_tokens, allow_thinking_cfg=allow_tc
                )

                resp = client.post(url_native, headers=headers, json=native_body)
                if resp.status_code == 200:
                    data = resp.json()
                    candidates = data.get("candidates", [])
                    if candidates:
                        content = candidates[0].get("content", {})
                        parts = content.get("parts", [])
                        texts = [p.get("text", "") for p in parts if "text" in p]
                        if texts:
                            try:
                                from ..services.model_service import model_service
                                model_service.mark_model_healthy(target_model)
                            except Exception:
                                pass
                            return "".join(texts).strip()
                    break
                else:
                    err_text = _extract_google_error(resp)
                    low_err = err_text.lower()
                    if allow_tc and resp.status_code == 400 and (
                        "thinking" in low_err or "budget" in low_err or "invalid argument" in low_err
                    ):
                        continue
                    _record_err(target_model, err_text)
                    print(f"Gemini native REST ({target_model}) status {resp.status_code}: {err_text}")
                    if resp.status_code in (401, 403):
                        _last_llm_error = f"Google Gemini API error: [{target_model}] {err_text}"
                        return None
                    if _is_unavailable_model_error(resp.status_code, err_text):
                        _record_rejected_gemini_model(
                            target_model, err_text, key, candidate_models, idx, refreshed_dynamic
                        )
                        model_unavailable = True
                    elif resp.status_code == 429:
                        try:
                            from ..services.model_service import model_service
                            delay = model_service.parse_retry_after_seconds(err_text)
                            model_service.mark_model_cooldown(
                                target_model,
                                delay,
                                is_daily=model_service.is_daily_quota_error(err_text) or delay >= 1800.0,
                            )
                        except Exception:
                            pass
                        rate_limited_skip = True
                    break
            except Exception as err:
                _record_err(target_model, str(err))
                print(f"Gemini native REST ({target_model}) error: {sanitize_error_message(err)}")
                break

        if model_unavailable or rate_limited_skip:
            continue

        # ── Tier 2: OpenAI-compatible endpoint (/v1beta/openai/chat/completions) ──
        try:
            url_openai = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
            headers = {
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            }
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": user_prompt})

            payload = {
                "model": target_model,
                "messages": messages,
                "temperature": float(temperature),
                "max_tokens": int(max_tokens),
            }

            resp = client.post(url_openai, headers=headers, json=payload)
            if resp.status_code == 200:
                data = resp.json()
                choices = data.get("choices", [])
                if choices and "message" in choices[0]:
                    content = choices[0]["message"].get("content", "")
                    if content and content.strip():
                        return content.strip()
            else:
                err_text = _extract_google_error(resp)
                _record_err(target_model, err_text)
                print(f"Gemini OpenAI endpoint ({target_model}) status {resp.status_code}: {err_text}")
                if resp.status_code in (401, 403):
                    break
        except Exception as err:
            _record_err(target_model, str(err))
            print(f"Gemini OpenAI endpoint ({target_model}) error: {sanitize_error_message(err)}")

        # ── Tier 3: Native Gemini REST endpoint (v1beta combined prompt fallback) ──
        try:
            url_native = f"https://generativelanguage.googleapis.com/v1beta/models/{target_model}:generateContent"
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": key,
            }
            combined_prompt = f"{system_prompt}\n\n{user_prompt}" if system_prompt else user_prompt
            native_body_combined: Dict[str, Any] = {
                "contents": [
                    {
                        "parts": [{"text": combined_prompt}],
                    }
                ],
                "generationConfig": _generation_config(
                    target_model, temperature, max_tokens, allow_thinking_cfg=False
                ),
            }

            resp = client.post(url_native, headers=headers, json=native_body_combined)
            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates", [])
                if candidates:
                    content = candidates[0].get("content", {})
                    parts = content.get("parts", [])
                    texts = [p.get("text", "") for p in parts if "text" in p]
                    if texts:
                        return "".join(texts).strip()
            else:
                err_text = _extract_google_error(resp)
                _record_err(target_model, err_text)
                print(f"Gemini native combined ({target_model}) status {resp.status_code}: {err_text}")
                if resp.status_code in (401, 403):
                    break
        except Exception as err:
            _record_err(target_model, str(err))
            print(f"Gemini native combined ({target_model}) error: {sanitize_error_message(err)}")

    reported_err = primary_err or last_err
    _last_llm_error = f"Google Gemini API error: {reported_err}" if reported_err else "Failed to get response from Gemini endpoints."
    return None


def _call_unified_llm(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    max_tokens: int = 1500,
    model: Optional[str] = None,
) -> str:
    """
    Unified LLM caller powered by Google Gemini.
    """
    global _last_llm_error
    gemini_key = Config.get_gemini_key() or Config.GEMINI_API_KEY

    if gemini_key:
        gemini_result = _call_gemini_api(
            model=model or Config.LLM_MODEL,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=gemini_key,
        )
        if gemini_result:
            return gemini_result
        _safe_err = str(_last_llm_error).encode("ascii", errors="replace").decode("ascii")
        print(f"[WARN] Gemini call failed: {_safe_err}")

    if _last_llm_error:
        raise RuntimeError(_last_llm_error)

    raise RuntimeError("No Google Gemini API key detected. Please configure GEMINI_API_KEY in environment variables.")


def _history_turns_to_gemini_contents(
    history_turns: List[Dict[str, Any]],
    volatile_user_prompt: str,
) -> List[Dict[str, Any]]:
    contents: List[Dict[str, Any]] = []
    for t in history_turns:
        role = t.get("role", "user")
        blocks = t.get("content_blocks") or []
        if role == "system":
            contents.append({"role": "user", "parts": [{"text": t.get("text", "")}]})
        elif role == "assistant":
            parts = []
            for b in blocks:
                if b.get("type") == "text" and b.get("text"):
                    parts.append({"text": b["text"]})
                elif b.get("type") == "tool_use" and b.get("tool_name"):
                    parts.append({
                        "functionCall": {
                            "name": b["tool_name"],
                            "args": b.get("tool_input") or {},
                        }
                    })
            if not parts and t.get("text"):
                parts = [{"text": t["text"]}]
            if parts:
                contents.append({"role": "model", "parts": parts})
        elif role == "tool":
            parts = []
            for b in blocks:
                if b.get("type") == "tool_result" and b.get("tool_name"):
                    out = b.get("tool_output")
                    resp_obj = out if isinstance(out, dict) else {"result": out}
                    parts.append({
                        "functionResponse": {
                            "name": b["tool_name"],
                            "response": resp_obj,
                        }
                    })
            if parts:
                contents.append({"role": "user", "parts": parts})
        else:
            txt = t.get("text") or ""
            if txt:
                contents.append({"role": "user", "parts": [{"text": txt}]})

    if volatile_user_prompt:
        contents.append({"role": "user", "parts": [{"text": volatile_user_prompt}]})
    return contents


def _call_structured_tool_turn(
    system_instruction: str,
    contents: List[Dict[str, Any]],
    tool_schemas: List[Dict[str, Any]],
    temperature: float = 0.2,
    max_tokens: int = 1200,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute one structured multi-turn LLM step supporting native function calling
    on Google Gemini. Returns {"text": str, "tool_calls": [...]}.
    """
    gemini_key = Config.get_gemini_key() or Config.GEMINI_API_KEY
    if gemini_key:
        candidates_list = _build_gemini_candidates(model or Config.LLM_MODEL, gemini_key)
        client = _get_httpx_client()
        for clean_model in candidates_list:
            if tool_schemas and "gemma" in clean_model.lower():
                continue
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{clean_model}:generateContent"
            try:
                from ..services.model_service import model_service
                model_service.record_model_request(clean_model)
            except Exception:
                pass
            body: Dict[str, Any] = {
                "contents": contents,
                "generationConfig": _generation_config(clean_model, temperature, max_tokens),
            }
            if system_instruction and "gemma" not in clean_model.lower():
                body["system_instruction"] = {"parts": [{"text": system_instruction}]}
            if tool_schemas:
                body["tools"] = [{"functionDeclarations": tool_schemas}]
            try:
                resp = client.post(
                    url,
                    headers={"Content-Type": "application/json", "x-goog-api-key": gemini_key},
                    json=body,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    cands = data.get("candidates", [])
                    if cands:
                        try:
                            from ..services.model_service import model_service
                            model_service.mark_model_healthy(clean_model)
                        except Exception:
                            pass
                        parts = cands[0].get("content", {}).get("parts", [])
                        texts = [p.get("text", "") for p in parts if "text" in p]
                        calls = []
                        for idx, p in enumerate(parts):
                            if "functionCall" in p:
                                fc = p["functionCall"]
                                calls.append({
                                    "id": f"call_{int(time.time()*1000)}_{idx}",
                                    "name": fc.get("name"),
                                    "args": fc.get("args") or {},
                                })
                        return {"text": "".join(texts).strip(), "tool_calls": calls}
                elif resp.status_code == 429:
                    err_txt = _extract_google_error(resp)
                    try:
                        from ..services.model_service import model_service
                        if _is_unavailable_model_error(resp.status_code, err_txt):
                            model_service.mark_model_unavailable(clean_model)
                        else:
                            delay = model_service.parse_retry_after_seconds(err_txt)
                            model_service.mark_model_cooldown(
                                clean_model,
                                delay,
                                is_daily=model_service.is_daily_quota_error(err_txt) or delay >= 1800.0,
                            )
                    except Exception:
                        pass
                    continue
                elif _is_unavailable_model_error(resp.status_code, _extract_google_error(resp)):
                    try:
                        from ..services.model_service import model_service
                        model_service.mark_model_unavailable(clean_model)
                    except Exception:
                        pass
                    continue
            except Exception as exc:
                print(f"Structured Gemini turn error ({clean_model}): {sanitize_error_message(exc)}")
                continue

    # Last-resort plain text fallback
    flat_user = "\n\n".join(
        p.get("text", "")
        for c in contents
        for p in c.get("parts", [])
        if "text" in p
    )
    return {
        "text": _call_unified_llm(system_instruction, flat_user, temperature, max_tokens, model),
        "tool_calls": [],
    }


async def run_memory_tool_loop(
    tenant_id: str,
    user_id: str,
    conversation_id: str,
    question: str,
    *,
    is_incognito: bool = False,
    workspace_id: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.4,
    max_tokens: int = 1024,
    memory_store: Any = None,
    max_tool_rounds: int = 3,
    intent: Optional[str] = None,
    sub_intent: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Assemble Zones A-D and execute on-demand memory tool calls (server-side isolated)
    for up to `max_tool_rounds`, returning final answer, atomic tool messages, and metadata.
    """
    from ..memory.context_assembler import ContextAssembler
    from ..memory.schemas import ContentBlock, MemoryMessage, MemoryToolContext, MessageRole
    from ..memory.store import get_memory_store
    from ..memory.tools import execute_memory_tool

    if intent or sub_intent:
        _, style_profile = resolve_intent_style(intent, question, sub_intent=sub_intent)
        temperature = float(style_profile["temperature"])

    store = memory_store or get_memory_store()
    assembler = ContextAssembler(store=store)
    assembled = await asyncio.to_thread(
        assembler.assemble,
        tenant_id,
        user_id,
        conversation_id,
        question,
        is_incognito=is_incognito,
        workspace_id=workspace_id,
        intent=intent,
        sub_intent=sub_intent,
    )

    ctx = MemoryToolContext(
        tenant_id=tenant_id,
        user_id=user_id,
        conversation_id=conversation_id,
        workspace_id=workspace_id,
        is_incognito=is_incognito,
    )
    contents = _history_turns_to_gemini_contents(
        assembled.history_messages, assembled.volatile_user_prompt
    )
    emitted_messages: List[MemoryMessage] = []
    final_text = ""

    for _ in range(max_tool_rounds + 1):
        step = await asyncio.to_thread(
            _call_structured_tool_turn,
            assembled.system_instruction,
            contents,
            assembled.tool_schemas,
            temperature,
            max_tokens,
            model,
        )
        calls = step.get("tool_calls") or []
        if not calls or is_incognito:
            final_text = step.get("text") or ""
            break

        assistant_blocks = []
        tool_result_blocks = []
        model_parts = []
        resp_parts = []

        for call in calls:
            cname = call["name"]
            cargs = call.get("args") or {}
            cid = call["id"]
            assistant_blocks.append(
                ContentBlock(type="tool_use", tool_call_id=cid, tool_name=cname, tool_input=cargs)
            )
            model_parts.append({"functionCall": {"name": cname, "args": cargs}})
            try:
                raw_out = await asyncio.to_thread(execute_memory_tool, cname, cargs, ctx, store)
                parsed_out = json.loads(raw_out)
            except Exception as tool_err:
                parsed_out = {"error": str(tool_err)}

            tool_result_blocks.append(
                ContentBlock(type="tool_result", tool_call_id=cid, tool_name=cname, tool_output=parsed_out)
            )
            resp_obj = parsed_out if isinstance(parsed_out, dict) else {"items": parsed_out}
            resp_parts.append({"functionResponse": {"name": cname, "response": resp_obj}})

        emitted_messages.append(
            MemoryMessage(
                tenant_id=tenant_id,
                conversation_id=conversation_id,
                user_id=user_id,
                role=MessageRole.ASSISTANT,
                content_blocks=assistant_blocks,
                plain_text=f"Tool call: {', '.join(c['name'] for c in calls)}",
            )
        )
        emitted_messages.append(
            MemoryMessage(
                tenant_id=tenant_id,
                conversation_id=conversation_id,
                user_id=user_id,
                role=MessageRole.TOOL,
                content_blocks=tool_result_blocks,
                plain_text=json.dumps([b.tool_output for b in tool_result_blocks], default=str)[:1200],
            )
        )
        contents.append({"role": "model", "parts": model_parts})
        contents.append({"role": "user", "parts": resp_parts})

    return {
        "answer": final_text,
        "emitted_tool_messages": emitted_messages,
        "cache_prefix_hash": assembled.cache_prefix_hash,
        "token_breakdown": assembled.zones.token_breakdown,
    }


async def _stream_gemini_api(
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    max_tokens: int = 1500,
    api_key: Optional[str] = None,
) -> AsyncGenerator[str, None]:
    """
    Stream token chunks from Google Gemini API using persistent keep-alive connections.
    Prefers Native Gemini SSE (:streamGenerateContent?alt=sse) for lowest latency, with
    OpenAI-compatible SSE fallback.
    """
    global _last_llm_error
    key = api_key or Config.get_gemini_key() or Config.GEMINI_API_KEY
    if not key:
        yield "Error: No Gemini API key found. Please check environment variables."
        return

    candidate_models = _build_gemini_candidates(model, key)
    async_client = _get_async_httpx_client()
    refreshed_dynamic = [False]
    _last_llm_error = ""

    idx = 0
    tried_models: Set[str] = set()
    while idx < len(candidate_models):
        target_model = candidate_models[idx]
        idx += 1
        tried_models.add(target_model)
        streamed_parts: List[str] = []
        streamed_any = False
        auth_failed = False
        model_unavailable = False
        rate_or_timeout = False
        finish_reason: Optional[str] = None
        stream_errored = False

        # ── Primary: Native Gemini SSE (lowest latency + native thinkingConfig support) ──
        try:
            from ..services.model_service import model_service
            model_service.record_model_request(target_model)
        except Exception:
            pass
        for allow_tc in (True, False):
            try:
                url_native = f"https://generativelanguage.googleapis.com/v1beta/models/{target_model}:streamGenerateContent?alt=sse"
                headers = {"Content-Type": "application/json", "x-goog-api-key": key}
                native_body = _build_native_gemini_payload(
                    target_model, system_prompt, user_prompt, temperature, max_tokens, allow_thinking_cfg=allow_tc
                )

                async with async_client.stream("POST", url_native, headers=headers, json=native_body) as resp:
                    if resp.status_code == 200:
                        async for line in resp.aiter_lines():
                            line = line.strip()
                            if line.startswith("data:"):
                                data_str = line[5:].strip()
                                if not data_str or data_str == "[DONE]":
                                    continue
                                try:
                                    chunk_obj = json.loads(data_str)
                                    candidates = chunk_obj.get("candidates", [])
                                    if candidates:
                                        cand = candidates[0]
                                        if cand.get("finishReason"):
                                            finish_reason = cand["finishReason"]
                                        parts = cand.get("content", {}).get("parts", [])
                                        for p in parts:
                                            if p.get("thought"):
                                                continue
                                            txt = p.get("text", "")
                                            if txt:
                                                streamed_any = True
                                                streamed_parts.append(txt)
                                                yield txt
                                except Exception:
                                    pass
                        break
                    else:
                        body_bytes = await resp.aread()
                        try:
                            err_json = json.loads(body_bytes.decode("utf-8", errors="ignore"))
                            err_msg = (err_json.get("error") or {}).get("message") or body_bytes[:200].decode("utf-8", errors="ignore")
                        except Exception:
                            err_msg = body_bytes[:200].decode("utf-8", errors="ignore")
                        if allow_tc and resp.status_code == 400 and (
                            "thinking" in err_msg.lower()
                            or "budget" in err_msg.lower()
                            or "invalid argument" in err_msg.lower()
                        ):
                            continue
                        if not _last_llm_error:
                            _last_llm_error = f"Google Gemini API error: [{target_model}] {err_msg}"
                        print(f"Gemini native stream ({target_model}) status {resp.status_code}: {err_msg}")
                        if resp.status_code in (401, 403):
                            auth_failed = True
                        elif _is_unavailable_model_error(resp.status_code, err_msg):
                            _record_rejected_gemini_model(
                                target_model, err_msg, key, candidate_models, idx, refreshed_dynamic
                            )
                            model_unavailable = True
                        elif resp.status_code in (429, 500, 502, 503, 504):
                            if resp.status_code == 429:
                                try:
                                    from ..services.model_service import model_service
                                    delay = model_service.parse_retry_after_seconds(err_msg)
                                    model_service.mark_model_cooldown(
                                        target_model,
                                        delay,
                                        is_daily=model_service.is_daily_quota_error(err_msg) or delay >= 1800.0,
                                    )
                                except Exception:
                                    pass
                            rate_or_timeout = True
                        break
            except Exception as err:
                stream_errored = True
                rate_or_timeout = True
                if not _last_llm_error:
                    _last_llm_error = f"Google Gemini stream error: [{target_model}] {sanitize_error_message(err)}"
                print(f"Gemini native stream error ({target_model}): {sanitize_error_message(err)}")
                break

        # Handle mid-stream recitation/interruption instead of returning half a sentence
        so_far = "".join(streamed_parts)
        if streamed_any and (finish_reason == "RECITATION" or (stream_errored and len(so_far.strip()) < 180)):
            print(f"Gemini stream interrupted ({finish_reason or 'stream_error'}); completing via paraphrase recovery.")
            recovery_prompt = (
                f"{user_prompt}\n\n"
                f"IMPORTANT: Synthesize and paraphrase all facts completely in your own original wording "
                f"(never copy snippet sentences verbatim). Continue seamlessly after: {so_far[-160:]!r}"
            )
            tail = await asyncio.to_thread(
                _call_gemini_api,
                target_model,
                system_prompt,
                recovery_prompt,
                max(float(temperature), 0.45),
                max_tokens,
                key,
            )
            if tail:
                yield (" " if so_far and not so_far.endswith((" ", "\n")) and not tail.startswith((" ", "\n")) else "") + tail
            return

        if streamed_any:
            try:
                from ..services.model_service import model_service
                model_service.mark_model_healthy(target_model)
            except Exception:
                pass
            return
        if auth_failed:
            break
        if model_unavailable or rate_or_timeout:
            continue

        # ── Secondary: OpenAI-compatible streaming fallback ──
        try:
            url_openai = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
            headers = {
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            }
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": user_prompt})

            payload = {
                "model": target_model,
                "messages": messages,
                "temperature": float(temperature),
                "max_tokens": int(max_tokens),
                "stream": True,
            }

            async with async_client.stream("POST", url_openai, headers=headers, json=payload) as resp:
                if resp.status_code == 200:
                    async for line in resp.aiter_lines():
                        line = line.strip()
                        if line.startswith("data: "):
                            data_str = line[6:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                chunk_obj = json.loads(data_str)
                                choices = chunk_obj.get("choices", [])
                                if choices:
                                    delta = choices[0].get("delta", {})
                                    content = delta.get("content", "")
                                    if content:
                                        streamed_any = True
                                        yield content
                            except Exception:
                                pass
        except Exception as err:
            print(f"Gemini OpenAI stream error ({target_model}): {err}")

        if streamed_any:
            return

    # Only invoke synchronous non-stream fallback if an untried, non-cooled candidate exists
    remaining_fallbacks = [m for m in candidate_models if m not in tried_models]
    if remaining_fallbacks:
        fallback_model = next(
            (m for m in remaining_fallbacks if "pro" not in (m or "").lower()),
            remaining_fallbacks[0],
        )
        fallback = await asyncio.to_thread(
            _call_gemini_api,
            fallback_model,
            system_prompt,
            user_prompt,
            temperature,
            max_tokens,
            key,
        )
        if fallback:
            yield fallback


async def _stream_unified_llm(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    max_tokens: int = 1500,
    model: Optional[str] = None,
) -> AsyncGenerator[str, None]:
    """Unified LLM streaming caller powered by Google Gemini."""
    gemini_key = Config.get_gemini_key() or Config.GEMINI_API_KEY
    if gemini_key:
        yielded = False
        async for chunk in _stream_gemini_api(
            model=model or Config.LLM_MODEL,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=gemini_key,
        ):
            yielded = True
            yield chunk
        if yielded:
            return

    yield _call_unified_llm(system_prompt, user_prompt, temperature, max_tokens, model)


MAX_RERANK_CANDIDATES = int(os.getenv("MAX_RERANK_CANDIDATES", "18"))
MAX_RERANK_DOC_CHARS  = int(os.getenv("MAX_RERANK_DOC_CHARS",  "1200"))
MIN_RELEVANCE_SCORE   = float(os.getenv("MIN_RELEVANCE_SCORE",  "0.2"))
MIN_USEFUL_PDF_SCORE  = float(os.getenv("MIN_USEFUL_PDF_SCORE", "0.3"))

# ─────────────────────────────────────────────
# 4-TIER INTENT CLASSIFICATION PIPELINE ADAPTER
# ─────────────────────────────────────────────

VALID_INTENTS = {
    "FACTUAL_LOOKUP", "SUMMARIZE", "GENERATE_NOTES",
    "COMPARE", "WEB_SEARCH", "CASUAL_CHAT", "CONVERSATION_RECALL",
    "CODE_REQUEST", "META_QUESTION", "FACTUAL_LOOKUP_WEB_FALLBACK",
    "ATS_RESUME",
    "DIRECT", "CREATIVE_CHAT", "LOCAL_RAG", "GRAPH_RAG",
    "CODE_AGENT", "DEEP_RESEARCH", "CLARIFY_USER", "BLOCKED_SECURITY",
}
VALID_RETRIEVAL_MODES = {"rag", "full_document", "graph_rag", "web", "hybrid", "none"}

# ─────────────────────────────────────────────
# SHA-256 MULTI-LAYER CACHE (Direct, Semantic, Retrieval, Embedding)
# ─────────────────────────────────────────────
from ..cache import get_cache_manager

CACHE_TTL_SECONDS = Config.DIRECT_CACHE_TTL_SECONDS
CACHE_MAX_SIZE = Config.DIRECT_CACHE_MAX_SIZE


class _QueryCacheCompatProxy(dict):
    """Backward-compatible proxy so `hybrid._query_cache.clear()` resets all cache layers."""

    def clear(self) -> None:  # type: ignore[override]
        super().clear()
        get_cache_manager().clear_all()

    def __len__(self) -> int:
        return len(get_cache_manager().direct_cache._store._entries)


_query_cache: Dict[str, Any] = _QueryCacheCompatProxy()


def _cache_key(
    question: str,
    user_id: str,
    search_type: str,
    filename: Optional[str],
    model: Optional[str] = None,
    tenant_id: Optional[str] = None,
    conversation_context: Optional[str] = None,
    intent: Optional[str] = None,
) -> str:
    mgr = get_cache_manager()
    return mgr.direct_cache.build_key(
        question=question,
        user_id=user_id,
        search_type=search_type,
        filename=filename,
        model=model,
        tenant_id=tenant_id,
        doc_version=mgr.get_user_version(user_id),
        conversation_context=conversation_context,
        intent=intent,
    )


def _cache_get(key: str) -> Optional[Dict[str, Any]]:
    cached = get_cache_manager().direct_cache.get(key)
    if cached is not None:
        print("⚡ Direct SHA-256 cache hit — returning cached result")
    return cached


def _cache_set(key: str, data: Dict[str, Any], user_id: str = "") -> None:
    get_cache_manager().direct_cache.set(key, data, user_id=user_id)


def _make_cached_retrievers(
    *,
    incognito: bool,
    retrieval_hits: List[str],
    web_search_depth: str = "basic",
):
    """Build SHA-256 RetrievalCache-backed wrappers for RAG, GraphRAG, Full-Doc, and Web."""
    mgr = get_cache_manager()

    def _closed(query: str, uid: str, top_k: int = 5, filename: Optional[str] = None):
        res, hit = mgr.cached_retrieve(
            retriever="closed_rag",
            query=query,
            user_id=uid,
            filename=filename,
            top_k=top_k,
            incognito=incognito,
            fetch_fn=lambda: search_closed_domain(query, uid, top_k=top_k, filename=filename),
        )
        if hit:
            retrieval_hits.append("closed_rag")
        return res

    def _graph(query: str, uid: str, top_k: int = 8, filename: Optional[str] = None):
        res, hit = mgr.cached_retrieve(
            retriever="graph_rag",
            query=query,
            user_id=uid,
            filename=filename,
            top_k=top_k,
            incognito=incognito,
            fetch_fn=lambda: search_graph_rag(query, uid, top_k=top_k, filename=filename),
        )
        if hit:
            retrieval_hits.append("graph_rag")
        return res

    def _fetch_web(query: str, top_k: int):
        try:
            params = inspect.signature(search_open_domain).parameters
            if "search_depth" in params and web_search_depth == "advanced":
                return search_open_domain(query, top_k=top_k, search_depth="advanced")
        except Exception:
            pass
        return search_open_domain(query, top_k=top_k)

    def _web(query: str, top_k: int = 5):
        res, hit = mgr.cached_retrieve(
            retriever="open_web",
            query=query,
            top_k=top_k,
            incognito=incognito,
            fetch_fn=lambda: _fetch_web(query, top_k),
        )
        if hit:
            retrieval_hits.append("open_web")
        return res

    def _full_doc(uid: str, fname: str, max_chars: Optional[int] = 14000):
        def _call_full_doc():
            if max_chars != 14000:
                try:
                    if "max_chars" in inspect.signature(fetch_full_document).parameters:
                        return fetch_full_document(uid, fname, max_chars=max_chars)
                except Exception:
                    pass
            return fetch_full_document(uid, fname)

        cache_q = fname if max_chars == 14000 else f"{fname}::max={max_chars}"
        res, hit = mgr.cached_retrieve(
            retriever="full_document",
            query=cache_q,
            user_id=uid,
            filename=fname,
            top_k=1,
            incognito=incognito,
            fetch_fn=_call_full_doc,
        )
        if hit:
            retrieval_hits.append("full_document")
        return res

    return _closed, _graph, _web, _full_doc


def _scope_to_legacy_mode(scope_value: str) -> str:
    mapping = {
        "none": "none",
        "local_fact_rag": "rag",
        "full_document": "full_document",
        "global_synthesis_graphrag": "graph_rag",
        "live_web": "web",
        "hybrid_rag_web": "hybrid",
    }
    return mapping.get(scope_value, "rag")


def route_query(
    question: str,
    filename: Optional[str] = None,
    conversation_context: Optional[str] = None,
    search_type: str = "hybrid",
) -> Dict[str, str]:
    """
    Backward-compatible adapter invoking the 4-tier IntentPipeline.
    Returns {intent, retrieval_mode, rewritten_query}.
    """
    from ..routing.pipeline import IntentPipeline
    from ..routing.taxonomy import PipelineRequest

    pipeline = IntentPipeline(llm_caller=_call_unified_llm)
    decision = pipeline.classify_and_plan(
        PipelineRequest(
            question=question,
            filename=filename,
            conversation_context=conversation_context,
            search_type=search_type,
        )
    )
    return {
        "intent": decision.intent.value.upper(),
        "retrieval_mode": _scope_to_legacy_mode(decision.retrieval_scope.value),
        "rewritten_query": decision.rewritten_query,
    }


# ─────────────────────────────────────────────
# FULL DOCUMENT FETCH
# ─────────────────────────────────────────────

def fetch_full_document(user_id: str, filename: str, max_chars: Optional[int] = 14000) -> str:
    """Fetch all chunks in order and reconstruct full document text (with RAM fast-path)."""
    try:
        try:
            from ..vector_store import get_cached_document_text, cache_document_text
            cached_txt = get_cached_document_text(user_id, filename)
            if cached_txt:
                if max_chars is not None and len(cached_txt) > max_chars:
                    return cached_txt[:max_chars] + "\n...[document truncated]"
                return cached_txt
        except ImportError:
            cache_document_text = None

        sb = None
        try:
            from ..vector_store import supabase as vs_supabase
            sb = vs_supabase
        except ImportError:
            pass
        if sb is None and closed_supabase is not None:
            sb = closed_supabase
        if sb is None:
            print("fetch_full_document: no supabase client")
            return ""

        response = sb.table("document_chunks") \
            .select("chunk_text, chunk_index") \
            .eq("user_id", user_id) \
            .eq("filename", filename) \
            .order("chunk_index") \
            .execute()

        if not response.data:
            return ""

        full_text = "\n".join([c["chunk_text"] for c in response.data])
        print(f"📄 Full doc: {len(response.data)} chunks, {len(full_text)} chars")
        if cache_document_text is not None:
            cache_document_text(user_id, filename, full_text)

        if len(full_text) > 0 and max_chars is not None and len(full_text) > max_chars:
            full_text = full_text[:max_chars] + "\n...[document truncated]"
        return full_text

    except Exception as e:
        print(f"fetch_full_document error: {e}")
        return ""


# ─────────────────────────────────────────────
# ANSWER GENERATORS
# ─────────────────────────────────────────────

def _call_llm(system_prompt: str, user_prompt: str, temperature: float, max_tokens: int, fallback_msg: str, error_prefix: str, model: Optional[str] = None) -> str:
    active_model = model or Config.LLM_MODEL
    try:
        return _call_unified_llm(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            model=active_model,
        )
    except Exception as e:
        err_msg = str(e)
        print(f"{error_prefix} (model: {active_model}): {err_msg}")
        if any(term in err_msg for term in ["API key", "Gemini", "Google", "Render", "quota", "UNAUTHENTICATED", "INVALID_ARGUMENT", "PERMISSION_DENIED", "not found"]):
            return (
                f"**AI Connection Notice**\n\n"
                f"{err_msg}\n\n"
                f"> **Fix**: Please check your API key in environment variables. A valid Google Gemini API key starts with `AIzaSy...` and can be generated for free at [Google AI Studio](https://aistudio.google.com/app/apikey)."
            )
        return fallback_msg


def get_identity_prompts(question: str, conversation_context: Optional[str] = None):
    return build_identity_prompts(question, conversation_context)


def answer_identity_question(
    question: str,
    conversation_context: Optional[str] = None,
    model: Optional[str] = None,
) -> str:
    system_prompt, prompt, temp, max_tokens = get_identity_prompts(question, conversation_context)
    return _call_llm(
        system_prompt=system_prompt,
        user_prompt=prompt,
        temperature=temp,
        max_tokens=max_tokens,
        fallback_msg="I was developed by Ajay Raj, a young and passionate AI developer from Kerala, India. He built me from the ground up using limited resources, overcoming hardware constraints to create a powerful, hybrid AI assistant.",
        error_prefix="Identity answer error",
        model=model,
    )


def get_conversational_prompts(
    question: str,
    conversation_context: Optional[str] = None,
    intent: str = "CASUAL_CHAT",
    code_sandbox: bool = False,
    sub_intent: Optional[str] = None,
    dimensions: Any = None,
):
    return build_conversational_prompts(
        question,
        conversation_context=conversation_context,
        intent=intent,
        code_sandbox=code_sandbox,
        sub_intent=sub_intent,
        dimensions=dimensions,
    )


def generate_conversational_answer(
    question: str,
    conversation_context: Optional[str] = None,
    intent: str = "CASUAL_CHAT",
    model: Optional[str] = None,
) -> str:
    system_prompt, prompt, temp, max_tokens = get_conversational_prompts(question, conversation_context, intent)
    return _call_llm(
        system_prompt=system_prompt,
        user_prompt=prompt,
        temperature=temp,
        max_tokens=max_tokens,
        fallback_msg="I had trouble with that. Please try again.",
        error_prefix="Conversational answer error",
        model=model,
    )


def get_full_document_prompts(
    question: str,
    full_text: str,
    filename: str,
    intent: str,
    conversation_context: Optional[str] = None,
    target_pages: Optional[int] = None,
    dimensions: Any = None,
):
    return build_full_document_prompts(
        question,
        full_text,
        filename,
        intent,
        conversation_context=conversation_context,
        target_pages=target_pages,
        dimensions=dimensions,
    )


def generate_full_document_answer(
    question: str,
    full_text: str,
    filename: str,
    intent: str,
    conversation_context: Optional[str] = None,
    model: Optional[str] = None,
) -> str:
    """Full document LLM answer — for SUMMARIZE, GENERATE_NOTES, COMPARE."""
    system_prompt, prompt, temp, max_tokens = get_full_document_prompts(
        question, full_text, filename, intent, conversation_context
    )
    return _call_llm(
        system_prompt=system_prompt,
        user_prompt=prompt,
        temperature=temp,
        max_tokens=max_tokens,
        fallback_msg="I had trouble processing the document. Please try again.",
        error_prefix="Full document answer error",
        model=model,
    )


def analyze_resume(
    full_text: str,
    filename: str,
    conversation_context: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    ATS Resume Analyzer — sends full document to LLM with a structured prompt
    that returns JSON scores for each resume section.
    """
    context_section = ""
    if conversation_context:
        context_section = f"Previous conversation:\n{conversation_context[-500:]}\n\n"

    prompt = f"""{context_section}You are an expert ATS (Applicant Tracking System) resume analyzer.

Analyze the following resume thoroughly and provide a detailed ATS score.

RESUME TEXT:
---
{full_text[:12000]}
---

You MUST return ONLY valid JSON in this exact format (no markdown, no pre-text, no post-text):
{{
  "overall_score": <number 1-10, can be decimal e.g. 7.5>,
  "summary": "<2-3 sentence overall assessment>",
  "sections": [
    {{
      "name": "Contact Information",
      "score": <number 1-10, can be decimal>,
      "feedback": "<specific feedback>",
      "improvements": ["<improvement 1>", "<improvement 2>"]
    }},
    {{
      "name": "Professional Summary",
      "score": <number 1-10, can be decimal>,
      "feedback": "<specific feedback>",
      "improvements": ["<improvement 1>", "<improvement 2>"]
    }},
    {{
      "name": "Work Experience",
      "score": <number 1-10, can be decimal>,
      "feedback": "<specific feedback>",
      "improvements": ["<improvement 1>", "<improvement 2>"]
    }},
    {{
      "name": "Skills & Keywords",
      "score": <number 1-10, can be decimal>,
      "feedback": "<specific feedback>",
      "improvements": ["<improvement 1>", "<improvement 2>"]
    }},
    {{
      "name": "Education",
      "score": <number 1-10, can be decimal>,
      "feedback": "<specific feedback>",
      "improvements": ["<improvement 1>", "<improvement 2>"]
    }},
    {{
      "name": "Formatting & ATS Compatibility",
      "score": <number 1-10, can be decimal>,
      "feedback": "<specific feedback>",
      "improvements": ["<improvement 1>", "<improvement 2>"]
    }}
  ],
  "top_strengths": ["<strength 1>", "<strength 2>", "<strength 3>"],
  "critical_fixes": ["<fix 1>", "<fix 2>", "<fix 3>"]
}}

SCORING GUIDE (Use a generous, constructive evaluation metric):
- 9-10: Exceptional, highly competitive (e.g., 9.5)
- 7.0-8.9: Strong, good potential with some improvements needed (e.g., 7.5 or 8.2)
- 5.0-6.9: Average, needs structural or content enhancements
- 3.0-4.9: Below average, requires significant work
- 1.0-2.9: Poor, complete rewrite recommended

Note: Be generous and constructive with scoring. A typical resume with decent formatting and experience should score around 7.0 - 8.5 rather than being harshly penalized. Provide a decimal score (like 7.5 or 8.2) for a more precise metric.
"""

    active_model = model or Config.LLM_MODEL
    try:
        raw = _call_unified_llm(
            system_prompt="You are an expert ATS resume analyzer. Return ONLY valid JSON. No markdown, no explanations, just the JSON object.",
            user_prompt=prompt,
            temperature=0.2,
            max_tokens=1500,
            model=active_model,
        )
        raw = raw.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(raw)

        if "overall_score" not in parsed or "sections" not in parsed:
            raise ValueError("Missing required fields")

        print(f"📊 ATS Resume Score: {parsed['overall_score']}/10")
        return parsed

    except Exception as e:
        print(f"ATS analysis error: {e}")
        return {
            "overall_score": 0,
            "summary": "Unable to analyze the resume. Please try again.",
            "sections": [],
            "top_strengths": [],
            "critical_fixes": ["Could not parse resume content"],
            "error": True,
        }


def get_rag_prompts(
    question: str,
    sources: List[Dict],
    conversation_context: Optional[str] = None,
    intent: str = "FACTUAL_LOOKUP",
    target_pages: Optional[int] = None,
    dimensions: Any = None,
):
    return build_rag_prompts(
        question,
        sources,
        conversation_context=conversation_context,
        intent=intent,
        target_pages=target_pages,
        dimensions=dimensions,
    )


def generate_answer(
    question: str,
    sources: List[Dict],
    conversation_context: Optional[str] = None,
    intent: str = "FACTUAL_LOOKUP",
    model: Optional[str] = None,
) -> str:
    """RAG answer generator — for PDF chunks, GraphRAG synthesis, Deep Research, and web results."""
    system_prompt, prompt, temp, max_tokens = get_rag_prompts(
        question, sources, conversation_context, intent
    )
    return _call_llm(
        system_prompt=system_prompt,
        user_prompt=prompt,
        temperature=temp,
        max_tokens=max_tokens,
        fallback_msg="I had trouble processing your request. Please try again.",
        error_prefix="Generate answer error",
        model=model,
    )


# ─────────────────────────────────────────────
# SCORING HELPERS
# ─────────────────────────────────────────────

def get_score(result: Dict[str, Any]) -> float:
    for field in ["similarity", "rerank_score", "score", "relevance_score", "keyword_score"]:
        if field in result and result[field] is not None:
            return float(result[field])
    return 0.0


def filter_results_by_relevance(
    results: List[Dict[str, Any]], min_score: float = MIN_RELEVANCE_SCORE
) -> List[Dict[str, Any]]:
    if not results:
        return []
    for r in results:
        if "extracted_score" not in r:
            r["extracted_score"] = get_score(r)
    filtered = [r for r in results if r.get("extracted_score", 0) >= min_score]
    if not filtered:
        max_score = max((r.get("extracted_score", 0) for r in results), default=0)
        print(f"📊 No results met threshold {min_score}. Max score: {max_score:.3f}")
        return []
    top_score = max(r.get("extracted_score", 0) for r in filtered)
    if len(filtered) > 1 and top_score >= 0.55:
        ratio = 0.52 if top_score >= 0.62 else 0.42
        rel_floor = max(min_score, top_score * ratio)
        pruned = [r for r in filtered if r.get("extracted_score", 0) >= rel_floor]
        if pruned:
            filtered = pruned
    return filtered


def check_pdf_quality(
    results: List[Dict[str, Any]], min_useful_score: float = MIN_USEFUL_PDF_SCORE
) -> tuple:
    if not results:
        return False, 0.0
    max_score = max((get_score(r) for r in results), default=0.0)
    has_useful = len(results) >= 1
    return has_useful, max_score


def _dedupe_sources(sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen, unique = set(), []
    for s in sources:
        key = (s.get("filename", ""), s.get("url", ""), (s.get("content") or "")[:160])
        if key not in seen:
            seen.add(key)
            unique.append(s)
    return unique


_LOW_SIGNAL_WEB_DOMAINS = frozenset({
    "askfuzz.ai",
    "veoaifree.com",
    "edgepedia.org",
    "layer3labs.io",
    "metadesignsolutions.com",
    "nacionale.com",
    "felloai.com",
    "nextomoro.com",
    "digifella.github.io",
})

_HIGH_AUTHORITY_DOMAINS = (
    "wikipedia.org",
    "arxiv.org",
    "github.com",
    "huggingface.co",
    "openai.com",
    "anthropic.com",
    "reuters.com",
    "techcrunch.com",
    "bloomberg.com",
    "apnews.com",
    "bbc.com",
    "nytimes.com",
    "karpathy.ai",
    "eurekalabs.ai",
    "ssi.inc",
    "pytorch.org",
    "python.org",
    "stanford.edu",
    "mit.edu",
)

_ADVANCED_WEB_QUERY_RE = re.compile(
    r"\b(?:who\s+is|currently|current|compare|comparison|versus|vs\.?|difference\s+between|benchmark)\b",
    re.IGNORECASE,
)


def _rank_web_sources_locally(query: str, sources: List[Dict[str, Any]], top_n: int = 4) -> List[Dict[str, Any]]:
    """
    Fast local ranking for Tavily web snippets (avoids an extra Cohere network hop on web search)
    while filtering low-credibility AI-aggregator domains and boosting authoritative sources.
    """
    if not sources:
        return []
    q_terms = {w for w in re.findall(r"[a-z0-9]{3,}", (query or "").lower())}
    scored: List[tuple[float, Dict[str, Any]]] = []
    for idx, src in enumerate(sources):
        url = str(src.get("url") or "").strip()
        host = ""
        if url:
            try:
                host = urlparse(url).netloc.lower().removeprefix("www.")
            except Exception:
                host = ""
        if host and any(host == bad or host.endswith(f".{bad}") for bad in _LOW_SIGNAL_WEB_DOMAINS):
            continue

        base_score = float(src.get("score") or src.get("similarity") or max(0.2, 0.9 - idx * 0.08))
        authority_bonus = 0.0
        if host.endswith(".edu") or host.endswith(".gov"):
            authority_bonus += 0.25
        elif any(host == auth or host.endswith(f".{auth}") for auth in _HIGH_AUTHORITY_DOMAINS):
            authority_bonus += 0.20

        txt = f"{src.get('title') or ''} {src.get('content') or ''}".lower()
        overlap = sum(1 for t in q_terms if t in txt)
        lexical_bonus = min(0.20, overlap * 0.03)
        scored.append((base_score + authority_bonus + lexical_bonus, src))

    # If all results were filtered out, preserve original slice safely
    if not scored:
        return sources[:top_n]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:top_n]]


def rerank_with_cohere(query: str, sources: List[Dict[str, Any]], top_n: int = 5) -> List[Dict[str, Any]]:
    api_key = getattr(Config, "COHERE_API_KEY", None) or os.getenv("COHERE_API_KEY")
    if not api_key or len(sources) <= 1:
        return sources[:top_n]
    candidates = sources[:MAX_RERANK_CANDIDATES]
    documents  = [(s.get("content") or "")[:MAX_RERANK_DOC_CHARS] for s in candidates]
    try:
        resp = httpx.post(
            "https://api.cohere.com/v2/rerank",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": getattr(Config, "COHERE_RERANK_MODEL", os.getenv("COHERE_RERANK_MODEL", "rerank-v3.5")),
                "query": query, "documents": documents, "top_n": min(top_n, len(candidates)),
            },
            timeout=6.0,
        )
        resp.raise_for_status()
        ranked = []
        for item in resp.json().get("results", []):
            idx = item.get("index")
            if idx is None or idx >= len(candidates):
                continue
            s = dict(candidates[idx])
            s["rerank_score"] = item.get("relevance_score", 0)
            s["extracted_score"] = s["rerank_score"]
            ranked.append(s)
        return ranked or sources[:top_n]
    except Exception as e:
        print(f"Cohere rerank error: {e}")
        return sources[:top_n]


def sanitize_verbose_response(answer: str) -> str:
    import re
    patterns = [
        r"The provided PDFs contain.*?(?:but|and) none of them",
        r"The documents appear to contain.*?but none of them",
        r"I couldn't find any relevant information related to .* in your uploaded PDF documents\.",
        r"Please make sure your PDF contains the relevant information.*?\.",
    ]
    result = answer
    for p in patterns:
        result = re.sub(p, "", result, flags=re.IGNORECASE)

    result = result.strip()
    return result if result else "I don't have that information available."


# ─────────────────────────────────────────────
# MAIN STREAMING AND BATCH ENTRY POINTS
# ─────────────────────────────────────────────

def _split_text_for_parallel_report(
    combined_text: str,
    *,
    max_sections: int = 5,
    slice_chars: int = 16000,
) -> List[str]:
    """Divide large document text into balanced sections covering start, middle, and end."""
    text = (combined_text or "").strip()
    if not text:
        return []
    total_len = len(text)
    if total_len <= slice_chars:
        return [text]

    section_count = min(max_sections, max(2, (total_len + slice_chars - 1) // slice_chars))
    step = total_len / section_count
    slices: List[str] = []
    for idx in range(section_count):
        start = int(idx * step)
        end = min(total_len, int((idx + 1) * step))
        segment = text[start:end]
        if len(segment) > slice_chars:
            segment = segment[:slice_chars]
        segment = segment.strip()
        if segment:
            slices.append(segment)
    return slices


def _status_event(stage: str, detail: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build a lightweight SSE status event driven by actual backend pipeline stage transitions."""
    return {"type": "status", "stage": stage, "detail": detail or {}}


async def hybrid_search_stream(
    question: str,
    user_id: str,
    search_type: str = "hybrid",
    conversation_context: Optional[str] = None,
    filename: Optional[str] = None,
    model: Optional[str] = None,
    *,
    model_pin: Optional[str] = None,
    web_search_force: Optional[str] = None,
    deep_research: bool = False,
    incognito: bool = False,
    attachments: Optional[List[Dict[str, Any]]] = None,
    available_documents: Optional[List[str]] = None,
    conversation_id: Optional[str] = None,
    tenant_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
    memory_store: Any = None,
) -> AsyncGenerator[Dict[str, Any], None]:
    """
    Streaming 4-Tier Agentic Hybrid RAG pipeline.
    Yields events:
      - {"type": "status", "stage": ..., "detail": {...}}
      - {"type": "metadata", "search_type_used": ..., "sources": [...], "routing_metadata": {...}}
      - {"type": "token", "chunk": "..."}
      - {"type": "ats_card", "resume_analysis": {...}, "content": "..."}
      - {"type": "done", "full_answer": "...", "sources": [...], "routing_metadata": {...}}
    """
    from ..routing.pipeline import IntentPipeline
    from ..routing.taxonomy import AttachmentInfo, IntentClass, PipelineRequest, RetrievalScope

    search_type = (search_type or "hybrid").lower()
    if search_type not in {"closed", "open", "hybrid"}:
        search_type = "hybrid"

    parsed_attachments = [
        AttachmentInfo(**att) if isinstance(att, dict) else att
        for att in (attachments or [])
    ]
    target_filenames: List[str] = []
    if filename:
        target_filenames.append(filename)
    for att in parsed_attachments:
        if att.filename and att.filename not in target_filenames:
            target_filenames.append(att.filename)
    single_filename: Optional[str] = target_filenames[0] if len(target_filenames) == 1 else None
    session_or_attached_filenames: List[str] = list(target_filenames)
    if not session_or_attached_filenames and available_documents:
        session_or_attached_filenames = [f for f in available_documents if f]
    dag_single_filename: Optional[str] = (
        session_or_attached_filenames[0] if len(session_or_attached_filenames) == 1 else single_filename
    )
    cache_filename_key: Optional[str] = (
        ", ".join(session_or_attached_filenames) if session_or_attached_filenames else filename
    )

    print(f"\n{'='*50}\n📝 [STREAM] Query: {question[:80]}\n📎 Files: {target_filenames or 'None'}\n{'='*50}")

    # ── Step 1: 4-Tier Intent Classification & DAG Planning (Stage 0 -> 1 -> 2 -> 3) ──
    pipeline = IntentPipeline(llm_caller=_call_unified_llm)
    decision = await asyncio.to_thread(
        pipeline.classify_and_plan,
        PipelineRequest(
            question=question,
            user_id=user_id,
            search_type=search_type,
            filename=single_filename,
            conversation_context=conversation_context,
            requested_model=model,
            model_pin=model_pin,
            web_search_force=web_search_force,
            deep_research=deep_research,
            incognito=incognito,
            attachments=parsed_attachments,
            available_documents=available_documents or [],
        ),
    )

    routing_meta = decision.to_telemetry_dict()
    active_model = decision.resolved_model
    rewritten_query = decision.rewritten_query
    scope = decision.retrieval_scope

    # Strict per-chat PDF isolation: when this chat session has NO attached or uploaded
    # documents, never query other chats' files via filename=None fallback.
    if not session_or_attached_filenames:
        if scope == RetrievalScope.HYBRID_RAG_WEB and search_type != "closed":
            scope = RetrievalScope.LIVE_WEB
            routing_meta["retrieval_scope"] = scope.value
            if decision.dag and decision.dag.steps:
                for st in decision.dag.steps:
                    if st.retrieval_scope == RetrievalScope.HYBRID_RAG_WEB:
                        st.retrieval_scope = RetrievalScope.LIVE_WEB
        elif scope in (RetrievalScope.LOCAL_FACT_RAG, RetrievalScope.GLOBAL_SYNTHESIS_GRAPHRAG, RetrievalScope.FULL_DOCUMENT) and search_type == "hybrid":
            scope = RetrievalScope.LIVE_WEB
            routing_meta["retrieval_scope"] = scope.value

    print(
        f"🎯 [4-TIER] Exit:S{decision.exit_stage} | Intent:{decision.intent.value} | "
        f"Scope:{scope.value} | Tier:{decision.model_tier.value} ({active_model}) | "
        f"{decision.total_latency_ms:.1f} ms"
    )

    # ── Step 1a: Stage 0 / Stage 2 Mandatory Security Block ──
    if decision.blocked:
        refusal = (
            "I cannot process this request because it triggered DualMind's security and prompt-safety gate."
        )
        yield {"type": "metadata", "search_type_used": "Conversation", "sources": [], "routing_metadata": routing_meta}
        yield {"type": "token", "chunk": refusal}
        yield {
            "type": "done",
            "full_answer": refusal,
            "sources": [],
            "search_type_used": "Conversation",
            "rewritten_query": question,
            "routing_metadata": routing_meta,
        }
        return

    # ── Step 1b: Stage 3 Clarification Gate ──
    if decision.clarify_user and decision.clarification_question:
        clarify_msg = decision.clarification_question
        yield {"type": "metadata", "search_type_used": "Conversation", "sources": [], "routing_metadata": routing_meta}
        yield {"type": "token", "chunk": clarify_msg}
        yield {
            "type": "done",
            "full_answer": clarify_msg,
            "sources": [],
            "search_type_used": "Conversation",
            "rewritten_query": rewritten_query,
            "routing_metadata": routing_meta,
        }
        return

    # ── Step 1c: SHA-256 Direct & Semantic Cache Lookup (skipped in incognito & identity/ATS) ──
    cache_mgr = get_cache_manager()
    retrieval_cache_hits: List[str] = []
    web_depth = (
        "advanced"
        if (decision.intent == IntentClass.DEEP_RESEARCH or _ADVANCED_WEB_QUERY_RE.search(rewritten_query or question))
        else "basic"
    )
    cached_closed_search, cached_graph_search, cached_open_search, cached_full_doc = _make_cached_retrievers(
        incognito=decision.incognito,
        retrieval_hits=retrieval_cache_hits,
        web_search_depth=web_depth,
    )

    cached, hit_type, cache_key = cache_mgr.lookup_response(
        question=question,
        user_id=user_id,
        search_type=search_type,
        filename=cache_filename_key,
        model=active_model,
        tenant_id=tenant_id,
        conversation_context=conversation_context,
        intent=decision.intent.value,
        sub_intent=decision.sub_intent,
        incognito=decision.incognito,
    )
    if cached:
        hit_meta = dict(routing_meta)
        hit_meta["cache_hit"] = hit_type
        hit_meta["cache_key"] = cache_key
        if hit_type == "semantic" and "_semantic_cache_similarity" in cached:
            hit_meta["semantic_cache_similarity"] = cached.pop("_semantic_cache_similarity")
            cached.pop("_semantic_cache_key", None)

        yield {
            "type": "metadata",
            "search_type_used": cached.get("search_type_used", "Conversation"),
            "sources": cached.get("sources", []),
            "routing_metadata": hit_meta,
        }
        if cached.get("resume_analysis"):
            yield {"type": "ats_card", "resume_analysis": cached["resume_analysis"], "content": cached.get("answer", "")}
        else:
            yield {"type": "token", "chunk": cached.get("answer", "")}
        yield {
            "type": "done",
            "full_answer": cached.get("answer", ""),
            "sources": cached.get("sources", []),
            "search_type_used": cached.get("search_type_used", "Conversation"),
            "resume_analysis": cached.get("resume_analysis"),
            "rewritten_query": cached.get("rewritten_query", rewritten_query),
            "routing_metadata": hit_meta,
        }
        return

    def _remember_response(payload: Dict[str, Any]) -> None:
        cache_mgr.store_response(
            direct_key=cache_key,
            question=question,
            user_id=user_id,
            search_type=search_type,
            filename=cache_filename_key,
            model=active_model,
            tenant_id=tenant_id,
            conversation_context=conversation_context,
            sub_intent=decision.sub_intent,
            incognito=decision.incognito,
            data=payload,
        )

    # ── Step 2a: DualMind Identity Bypass ──
    if decision.sub_intent == "meta_identity":
        yield {"type": "metadata", "search_type_used": "Conversation", "sources": [], "routing_metadata": routing_meta}
        system_prompt, prompt, temp, max_tokens = get_identity_prompts(question, conversation_context)
        accumulated = ""
        async for chunk in _stream_unified_llm(system_prompt, prompt, temp, max_tokens, model=active_model):
            accumulated += chunk
            yield {"type": "token", "chunk": chunk}
        yield {
            "type": "done",
            "full_answer": accumulated,
            "sources": [],
            "search_type_used": "Conversation",
            "rewritten_query": question,
            "routing_metadata": routing_meta,
        }
        return

    # ── Step 2b: ATS Resume Scoring Fast-Path ──
    ats_target = target_filenames[0] if target_filenames else filename
    if decision.sub_intent == "ats_resume" and ats_target:
        sources = [{"type": "PDF Document", "title": ats_target[:40], "content": "ATS Resume Analysis", "url": ""}]
        yield _status_event("ats_analysis", {"files": [ats_target[:40]]})
        yield {"type": "metadata", "search_type_used": "PDF Document", "sources": sources, "routing_metadata": routing_meta}
        full_text = await asyncio.to_thread(cached_full_doc, user_id, ats_target)
        if full_text:
            ats_data = await asyncio.to_thread(analyze_resume, full_text, ats_target, conversation_context, active_model)
            yield {"type": "ats_card", "resume_analysis": ats_data, "content": json.dumps(ats_data)}
            res_obj = {
                "answer": json.dumps(ats_data),
                "sources": sources,
                "search_type_used": "PDF Document",
                "closed_source_count": 1,
                "open_source_count": 0,
                "rewritten_query": "ATS resume analysis",
                "resume_analysis": ats_data,
            }
            _remember_response(res_obj)
            yield {
                "type": "done",
                "full_answer": json.dumps(ats_data),
                "sources": sources,
                "search_type_used": "PDF Document",
                "resume_analysis": ats_data,
                "rewritten_query": "ATS resume analysis",
                "routing_metadata": routing_meta,
            }
            return

    # ── Step 2c: No Retrieval (direct / creative_chat / code_agent without file) ──
    if scope == RetrievalScope.NONE:
        # Run 4-zone ContextAssembler + memory tool loop only when query signals personal memory,
        # diary updates, or past-thread recall; otherwise stream immediately token-by-token.
        import re as _re_mem
        _needs_memory_tools = bool(
            _re_mem.search(
                r"\b(i|my|me|mine|remember|forget|memory|diary|profile|prefer|preference|live|work|earlier|previous|last\s+(?:chat|session|time)|discussed|talked\s+about|back\s+in|as\s+of|standing\s+rule)\b",
                question or "",
                _re_mem.IGNORECASE,
            )
        )
        _will_run_memory = bool(
            conversation_id
            and not decision.incognito
            and decision.intent.value in ("direct", "creative_chat")
            and decision.sub_intent not in ("greeting", "meta_identity")
            and _needs_memory_tools
        )
        if _will_run_memory:
            yield _status_event("recalling_memory")
        elif decision.intent == IntentClass.CODE_AGENT:
            yield _status_event("writing_code")

        yield {"type": "metadata", "search_type_used": "Conversation", "sources": [], "routing_metadata": routing_meta}
        emitted_tool_msgs = []
        accumulated = ""

        if _will_run_memory:
            try:
                eff_tenant = tenant_id or user_id
                loop_res = await run_memory_tool_loop(
                    tenant_id=eff_tenant,
                    user_id=user_id,
                    conversation_id=conversation_id,
                    question=question,
                    is_incognito=decision.incognito,
                    workspace_id=workspace_id,
                    model=active_model,
                    memory_store=memory_store,
                    intent=decision.intent.value,
                    sub_intent=decision.sub_intent,
                )
                accumulated = loop_res.get("answer") or ""
                emitted_tool_msgs = loop_res.get("emitted_tool_messages") or []
                if accumulated:
                    yield {"type": "token", "chunk": accumulated}
            except Exception as mem_err:
                print(f"Memory tool loop fallback to standard stream: {mem_err}")
                accumulated = ""

        if not accumulated:
            system_prompt, prompt, temp, max_tokens = get_conversational_prompts(
                question,
                conversation_context,
                intent=decision.intent.value.upper(),
                code_sandbox=decision.code_sandbox,
                sub_intent=decision.sub_intent,
                dimensions=decision.dimensions,
            )
            if decision.sub_intent != "greeting":
                system_prompt = _append_cached_zone_b(
                    system_prompt,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    conversation_id=conversation_id,
                    workspace_id=workspace_id,
                    incognito=decision.incognito,
                )
            async for chunk in _stream_unified_llm(system_prompt, prompt, temp, max_tokens, model=active_model):
                accumulated += chunk
                yield {"type": "token", "chunk": chunk}

        if not (accumulated or "").strip():
            raise RuntimeError(
                _last_llm_error or "LLM returned an empty response. Please check your GEMINI_API_KEY configuration."
            )

        res_obj = {
            "answer": accumulated,
            "sources": [],
            "search_type_used": "Conversation",
            "closed_source_count": 0,
            "open_source_count": 0,
            "rewritten_query": rewritten_query,
        }
        _remember_response(res_obj)
        yield {
            "type": "done",
            "full_answer": accumulated,
            "sources": [],
            "search_type_used": "Conversation",
            "rewritten_query": rewritten_query,
            "routing_metadata": routing_meta,
            "emitted_tool_messages": [m.model_dump(mode="json") for m in emitted_tool_msgs],
        }
        return

    # ── Step 2c-bis: Ultra Deep Research Pipeline (Strictly UI-Triggered) ──
    if (bool(deep_research) or decision.sub_intent == "deep_research_toggle") and search_type != "closed":
        from .ultra_deep_research import (
            build_ultra_deep_synthesis_prompts,
            execute_ultra_deep_search,
        )

        yield _status_event("planning_research", {"query": (rewritten_query or question)[:90]})
        ultra_q: asyncio.Queue = asyncio.Queue()
        _ULTRA_DONE = object()

        async def _emit_ultra_status(stage: str, detail: Dict[str, Any]) -> None:
            if stage != "planning_research":
                await ultra_q.put(("status", _status_event(stage, detail)))

        async def _run_ultra_worker():
            try:
                res = await execute_ultra_deep_search(
                    rewritten_query or question,
                    user_id=user_id,
                    search_type=search_type,
                    conversation_context=conversation_context,
                    filenames=session_or_attached_filenames or None,
                    closed_search_fn=search_closed_domain if session_or_attached_filenames else None,
                    graph_search_fn=search_graph_rag if session_or_attached_filenames else None,
                    tavily_search_fn=search_open_domain,
                    exa_search_fn=search_exa_domain,
                    rerank_fn=rerank_with_cohere,
                    llm_caller=_call_unified_llm,
                    status_cb=_emit_ultra_status,
                    top_k_per_lane=6,
                    final_web_cap=12,
                    enrich_top_pages=2,
                )
                await ultra_q.put(("result", res))
            except Exception as ultra_err:
                await ultra_q.put(("error", ultra_err))
            finally:
                await ultra_q.put(("done", _ULTRA_DONE))

        ultra_task = asyncio.create_task(_run_ultra_worker())
        ultra_res = None
        while True:
            kind, val = await ultra_q.get()
            if kind == "status":
                yield val
            elif kind == "result":
                ultra_res = val
            elif kind == "error":
                raise val
            elif kind == "done":
                break
        await ultra_task

        ultra_closed = ultra_res.closed_sources
        ultra_web = ultra_res.web_sources
        ultra_ui_sources: List[Dict[str, Any]] = []
        ultra_pick = (ultra_closed[:4] + ultra_web[:8]) if (ultra_closed and ultra_web) else (ultra_closed[:6] + ultra_web[:10])
        for s in ultra_pick[:10]:
            is_pdf = s.get("source_type") == "PDF Document"
            ultra_ui_sources.append({
                "type": s.get("source_type"),
                "title": (s.get("filename") or "PDF")[:64] if is_pdf else (s.get("title") or "Web")[:72],
                "content": (s.get("content") or "")[:240],
                "url": s.get("url", ""),
            })

        routing_meta["ultra_deep_research"] = True
        routing_meta["providers_used"] = ultra_res.providers_used
        routing_meta["research_lanes"] = [
            {"id": ln.id, "label": ln.label, "provider": ln.provider, "query": ln.query}
            for ln in ultra_res.lanes
        ]

        if ultra_closed and ultra_web:
            ultra_mode = "Hybrid Search"
        elif ultra_closed:
            ultra_mode = "PDF Document"
        elif ultra_web:
            ultra_mode = "Web Search"
        else:
            ultra_mode = "No results"

        yield _status_event("synthesizing_report", {"sources": len(ultra_web) + len(ultra_closed)})
        yield {
            "type": "metadata",
            "search_type_used": ultra_mode,
            "sources": ultra_ui_sources,
            "closed_source_count": len(ultra_closed),
            "open_source_count": len(ultra_web),
            "routing_metadata": routing_meta,
        }

        sys_p, user_p, u_temp, u_max = build_ultra_deep_synthesis_prompts(
            question,
            web_sources=ultra_web,
            closed_sources=ultra_closed,
            lanes=ultra_res.lanes,
            conversation_context=conversation_context,
            dimensions=decision.dimensions,
        )
        sys_p = _append_cached_zone_b(
            sys_p,
            tenant_id=tenant_id,
            user_id=user_id,
            conversation_id=conversation_id,
            workspace_id=workspace_id,
            incognito=decision.incognito,
        )
        accumulated = ""
        async for chunk in _stream_unified_llm(sys_p, user_p, u_temp, u_max, model=active_model):
            accumulated += chunk
            yield {"type": "token", "chunk": chunk}

        clean_ultra = sanitize_verbose_response(accumulated) if accumulated.strip() else ""
        if not clean_ultra:
            raise RuntimeError(
                _last_llm_error or "LLM returned an empty response. Please check your GEMINI_API_KEY configuration."
            )

        res_obj = {
            "answer": clean_ultra,
            "sources": ultra_ui_sources,
            "search_type_used": ultra_mode,
            "closed_source_count": len(ultra_closed),
            "open_source_count": len(ultra_web),
            "rewritten_query": rewritten_query,
            "routing_metadata": routing_meta,
        }
        _remember_response(res_obj)
        yield {
            "type": "done",
            "full_answer": clean_ultra,
            "sources": ultra_ui_sources,
            "search_type_used": ultra_mode,
            "rewritten_query": rewritten_query,
            "routing_metadata": routing_meta,
        }
        return

    # ── Step 2d: Full Document & Parallel Large-PDF Report/Note Mode ──
    artifact_spec = detect_requested_artifact_spec(question)
    requested_pages = (artifact_spec or {}).get("target_pages")
    requested_artifact_fmt = (artifact_spec or {}).get("format")
    report_candidate_files = target_filenames or (
        session_or_attached_filenames
        if (artifact_spec and session_or_attached_filenames and scope != RetrievalScope.NONE)
        else []
    )
    wants_full_or_large_notes = bool(
        report_candidate_files
        and search_type != "open"
        and (
            scope == RetrievalScope.FULL_DOCUMENT
            or artifact_spec is not None
            or decision.sub_intent in ("summarize", "generate_notes")
        )
    )
    if wants_full_or_large_notes:
        yield _status_event("reading_documents", {"files": [fn[:40] for fn in report_candidate_files[:3]]})
        fetch_cap = 160000 if (artifact_spec or decision.sub_intent in ("summarize", "generate_notes") or len(report_candidate_files) > 1) else 14000
        full_texts = await asyncio.gather(
            *(asyncio.to_thread(cached_full_doc, user_id, fn, fetch_cap) for fn in report_candidate_files)
        )
        non_empty_pairs = [(fn, txt) for fn, txt in zip(report_candidate_files, full_texts) if txt]
        combined_len = sum(len(txt) for _, txt in non_empty_pairs)
        if len(non_empty_pairs) == len(report_candidate_files) and non_empty_pairs:
            if retrieval_cache_hits:
                routing_meta["retrieval_cache_hits"] = list(retrieval_cache_hits)
            sources = [
                {"type": "PDF Document", "title": fn[:40], "content": txt[:200], "url": ""}
                for fn, txt in non_empty_pairs
            ]
            combined_label = ", ".join(report_candidate_files)
            combined_text = (
                non_empty_pairs[0][1]
                if len(non_empty_pairs) == 1
                else "\n\n".join(f"=== Document: {fn} ===\n{txt}" for fn, txt in non_empty_pairs)
            )
            full_intent = (
                "GENERATE_NOTES"
                if (requested_pages or requested_artifact_fmt or decision.sub_intent == "generate_notes")
                else (decision.sub_intent or decision.intent.value).upper()
            )

            # Large document(s) (> 22k chars): run parallel section extraction wave before streaming synthesis
            if combined_len > 22000:
                slices = _split_text_for_parallel_report(combined_text, max_sections=5, slice_chars=16000)
                yield _status_event(
                    "analyzing_sections",
                    {"files": [fn[:40] for fn in report_candidate_files[:3]], "sections": len(slices)},
                )

                def _extract_one(idx_and_slice):
                    sec_idx, sec_txt = idx_and_slice
                    sp, up, t, mt = build_section_extract_prompt(
                        question, combined_label, sec_idx, len(slices), sec_txt
                    )
                    notes = _call_unified_llm(sp, up, t, mt, model=active_model)
                    return {"index": sec_idx, "total": len(slices), "label": combined_label[:48], "notes": notes or sec_txt[:1500]}

                section_briefs = await asyncio.gather(
                    *(asyncio.to_thread(_extract_one, (i + 1, sl)) for i, sl in enumerate(slices))
                )
                yield _status_event(
                    "drafting_report",
                    {"pages": requested_pages, "format": requested_artifact_fmt},
                )
                yield {"type": "metadata", "search_type_used": "PDF Document", "sources": sources, "routing_metadata": routing_meta}
                system_prompt, prompt, temp, max_tokens = build_large_report_synthesis_prompts(
                    question,
                    list(section_briefs),
                    combined_label,
                    conversation_context=conversation_context,
                    intent=full_intent,
                    target_pages=requested_pages,
                    dimensions=decision.dimensions,
                )
            elif combined_len <= 22000 and (len(report_candidate_files) == 1 or artifact_spec or scope == RetrievalScope.FULL_DOCUMENT):
                yield {"type": "metadata", "search_type_used": "PDF Document", "sources": sources, "routing_metadata": routing_meta}
                system_prompt, prompt, temp, max_tokens = get_full_document_prompts(
                    question,
                    combined_text,
                    combined_label,
                    full_intent,
                    conversation_context,
                    target_pages=requested_pages,
                    dimensions=decision.dimensions,
                )
            else:
                system_prompt = None

            if system_prompt is not None:
                system_prompt = _append_cached_zone_b(
                    system_prompt,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    conversation_id=conversation_id,
                    workspace_id=workspace_id,
                    incognito=decision.incognito,
                )
                accumulated = ""
                async for chunk in _stream_unified_llm(system_prompt, prompt, temp, max_tokens, model=active_model):
                    accumulated += chunk
                    yield {"type": "token", "chunk": chunk}
                clean_answer = sanitize_verbose_response(accumulated)
                res_obj = {
                    "answer": clean_answer,
                    "sources": sources,
                    "search_type_used": "PDF Document",
                    "closed_source_count": 1,
                    "open_source_count": 0,
                    "rewritten_query": rewritten_query,
                }
                _remember_response(res_obj)
                yield {
                    "type": "done",
                    "full_answer": clean_answer,
                    "sources": sources,
                    "search_type_used": "PDF Document",
                    "rewritten_query": rewritten_query,
                    "routing_metadata": routing_meta,
                }
                return
        print("Full document fetch failed — falling back to DAG RAG")

    # ── Step 2e: Parallel DAG Retrieval (local_rag / graph_rag / web_search / deep_research) ──
    if scope == RetrievalScope.LIVE_WEB:
        yield _status_event("web_search", {"query": (rewritten_query or question)[:90]})
    elif scope == RetrievalScope.GLOBAL_SYNTHESIS_GRAPHRAG:
        yield _status_event("graph_search", {"files": [fn[:40] for fn in session_or_attached_filenames[:3]]})
    elif scope == RetrievalScope.HYBRID_RAG_WEB:
        _hybrid_stage = "deep_research" if decision.intent == IntentClass.DEEP_RESEARCH else "hybrid_search"
        yield _status_event(
            _hybrid_stage,
            {
                "query": (rewritten_query or question)[:90],
                "files": [fn[:40] for fn in session_or_attached_filenames[:3]],
            },
        )
    else:
        yield _status_event("doc_search", {"files": [fn[:40] for fn in session_or_attached_filenames[:3]]})

    is_deep_research_mode = (decision.intent == IntentClass.DEEP_RESEARCH) or bool(deep_research)
    try:
        def _no_session_docs_search(*_args, **_kwargs):
            return []

        dag_exec = await asyncio.wait_for(
            execute_dag_retrieval(
                dag=decision.dag,
                user_id=user_id,
                filename=dag_single_filename,
                search_type=search_type,
                local_search_fn=cached_closed_search if session_or_attached_filenames else _no_session_docs_search,
                graph_search_fn=cached_graph_search if session_or_attached_filenames else _no_session_docs_search,
                web_search_fn=cached_open_search,
                filenames=session_or_attached_filenames or None,
                deep_research=is_deep_research_mode,
            ),
            timeout=15.0,
        )
        closed_results = dag_exec.closed_results
        open_results = dag_exec.open_results
    except asyncio.TimeoutError:
        print("DAG retrieval timed out after 15s; continuing with partial/no sources.")
        closed_results = []
        open_results = []

    if not closed_results and target_filenames and search_type != "open":
        preview_chunks: List[Dict[str, Any]] = []
        for fn in target_filenames:
            preview_chunks.extend(await asyncio.to_thread(fetch_document_chunks_preview, user_id, fn, 8))
        if preview_chunks:
            closed_results = _dedupe_sources(preview_chunks)

    if closed_results:
        for r in closed_results:
            r["extracted_score"] = get_score(r)
        if decision.intent != IntentClass.GRAPH_RAG:
            subq_groups: Dict[int, List[Dict[str, Any]]] = {}
            for r in closed_results:
                subq_groups.setdefault(int(r.get("_subquery_idx", 0) or 0), []).append(r)
            if len(subq_groups) > 1:
                kept_multi: List[Dict[str, Any]] = []
                for sq_idx in sorted(subq_groups):
                    kept_multi.extend(filter_results_by_relevance(subq_groups[sq_idx], MIN_RELEVANCE_SCORE))
                closed_results = _dedupe_sources(kept_multi)
            else:
                closed_results = filter_results_by_relevance(closed_results, MIN_RELEVANCE_SCORE)
        has_useful, max_score = check_pdf_quality(closed_results, MIN_USEFUL_PDF_SCORE)
    else:
        has_useful, max_score = False, 0.0

    prompt_intent = decision.intent.value.upper()

    # Automatic web fallback in hybrid mode if PDF retrieval yielded no useful chunks
    if (
        search_type == "hybrid"
        and scope in (RetrievalScope.LOCAL_FACT_RAG, RetrievalScope.GLOBAL_SYNTHESIS_GRAPHRAG)
        and not open_results
        and (not closed_results or not has_useful or max_score < MIN_USEFUL_PDF_SCORE)
    ):
        print("📄 No useful PDF results — falling back to web search")
        yield _status_event("web_fallback", {"query": (rewritten_query or question)[:90]})
        try:
            open_results = await asyncio.wait_for(
                asyncio.to_thread(cached_open_search, rewritten_query, top_k=3),
                timeout=12.0,
            )
        except Exception as e:
            print(f"Web fallback error: {e}")
        if open_results:
            prompt_intent = "FACTUAL_LOOKUP_WEB_FALLBACK"

    if retrieval_cache_hits:
        routing_meta["retrieval_cache_hits"] = list(retrieval_cache_hits)

    # Guard against misleading "unseen document" general-knowledge hallucinations when target file(s) have 0 indexed chunks
    if (
        target_filenames
        and not closed_results
        and not open_results
        and scope in (RetrievalScope.FULL_DOCUMENT, RetrievalScope.LOCAL_FACT_RAG, RetrievalScope.GLOBAL_SYNTHESIS_GRAPHRAG)
    ):
        missing_names = ", ".join(f"**{fn}**" for fn in target_filenames)
        missing_msg = (
            f"I could not find any readable indexed text for {missing_names} in your document store. "
            "It may have failed extraction during upload or be a scanned image-only PDF. "
            "Please try re-uploading the PDF (or a text-selectable version) and ask again."
        )
        yield {"type": "metadata", "search_type_used": "No results", "sources": [], "closed_source_count": 0, "open_source_count": 0, "routing_metadata": routing_meta}
        yield {"type": "token", "chunk": missing_msg}
        yield {
            "type": "done",
            "full_answer": missing_msg,
            "sources": [],
            "search_type_used": "No results",
            "rewritten_query": rewritten_query,
            "routing_metadata": routing_meta,
        }
        return

    # ── Step 3: Assemble, Rerank (preserving document priority), and Expand Neighbors ──
    closed_sources = []
    for r in closed_results:
        item = dict(r)
        item["source_type"] = "PDF Document"
        closed_sources.append(item)

    open_sources = []
    for r in open_results:
        item = dict(r)
        item["source_type"] = "Web Search"
        open_sources.append(item)

    doc_rerank_cap = 12 if is_deep_research_mode else 8
    doc_expand_cap = 6 if is_deep_research_mode else 5
    web_rank_cap = 7 if is_deep_research_mode else 4
    ui_cap = 8 if is_deep_research_mode else 6

    if len(closed_sources) > 1:
        yield _status_event("reranking", {"count": len(closed_sources)})
        # Reserve top anchor hits per decomposed sub-query so secondary entities aren't squeezed out by Cohere rerank
        anchors: List[Dict[str, Any]] = []
        subq_buckets: Dict[int, List[Dict[str, Any]]] = {}
        for cs in closed_sources:
            subq_buckets.setdefault(int(cs.get("_subquery_idx", 0) or 0), []).append(cs)
        if len(subq_buckets) > 1:
            for sq_idx in sorted(subq_buckets):
                if sq_idx == 0:
                    continue
                top_for_sq = sorted(subq_buckets[sq_idx], key=get_score, reverse=True)
                if top_for_sq:
                    anchors.append(top_for_sq[0])
        closed_sources = _dedupe_sources(closed_sources)
        reranked = await asyncio.to_thread(
            rerank_with_cohere, rewritten_query, closed_sources, top_n=min(doc_rerank_cap, len(closed_sources))
        )
        closed_sources = _dedupe_sources(anchors + reranked)[:doc_rerank_cap]

    if closed_sources:
        closed_sources = await asyncio.to_thread(
            expand_chunk_neighbors, closed_sources, user_id, max_expand_chunks=doc_expand_cap, window=1, max_chars_per_chunk=2200
        )

    if open_sources:
        open_sources = _dedupe_sources(open_sources)
        open_sources = _rank_web_sources_locally(rewritten_query, open_sources, top_n=web_rank_cap)

    # Build UI response sources preserving document citations alongside web citations
    response_sources = []
    if is_deep_research_mode:
        ui_pick = (closed_sources[:4] + open_sources[:5]) if (closed_sources and open_sources) else (closed_sources[:6] + open_sources[:7])
    else:
        ui_pick = (closed_sources[:3] + open_sources[:4]) if (closed_sources and open_sources) else (closed_sources[:4] + open_sources[:5])
    for s in ui_pick[:ui_cap]:
        is_pdf = s.get("source_type") == "PDF Document"
        name = (s.get("filename") or "PDF")[:64] if is_pdf else (s.get("title") or "Web")[:72]
        response_sources.append({
            "type": s.get("source_type"),
            "title": name,
            "content": (s.get("content") or "")[:240],
            "url": s.get("url", ""),
        })

    if closed_sources and open_sources:
        mode_used = "Hybrid Search"
    elif closed_sources:
        mode_used = "PDF Document"
    elif open_sources:
        mode_used = "Web Search"
    else:
        mode_used = "No results"

    yield {
        "type": "metadata",
        "search_type_used": mode_used,
        "sources": response_sources,
        "closed_source_count": len(closed_sources),
        "open_source_count": len(open_sources),
        "routing_metadata": routing_meta,
    }

    # ── Step 4: Stream Answer using Tier-Resolved Model (with U-shaped evidence & Zone B diary) ──
    if len(closed_sources) > 2:
        from ..memory.context_assembler import order_u_shaped
        closed_sources = order_u_shaped(closed_sources)
    all_sources = closed_sources + open_sources

    system_prompt, prompt, temp, max_tokens = get_rag_prompts(
        rewritten_query,
        all_sources,
        conversation_context,
        prompt_intent,
        target_pages=requested_pages,
        dimensions=decision.dimensions,
    )
    system_prompt = _append_cached_zone_b(
        system_prompt,
        tenant_id=tenant_id,
        user_id=user_id,
        conversation_id=conversation_id,
        workspace_id=workspace_id,
        incognito=decision.incognito,
    )

    accumulated = ""
    async for chunk in _stream_unified_llm(system_prompt, prompt, temp, max_tokens, model=active_model):
        accumulated += chunk
        yield {"type": "token", "chunk": chunk}

    if not (accumulated or "").strip():
        raise RuntimeError(
            _last_llm_error or "LLM returned an empty response. Please check your GEMINI_API_KEY configuration."
        )

    clean_answer = sanitize_verbose_response(accumulated)

    result = {
        "answer": clean_answer,
        "sources": response_sources,
        "search_type_used": mode_used,
        "closed_source_count": len(closed_results),
        "open_source_count": len(open_results),
        "rewritten_query": rewritten_query,
        "routing_metadata": routing_meta,
    }
    _remember_response(result)

    yield {
        "type": "done",
        "full_answer": clean_answer,
        "sources": response_sources,
        "search_type_used": mode_used,
        "rewritten_query": rewritten_query,
        "routing_metadata": routing_meta,
    }


async def hybrid_search(
    question: str,
    user_id: str,
    search_type: str = "hybrid",
    conversation_context: Optional[str] = None,
    filename: Optional[str] = None,
    model: Optional[str] = None,
    *,
    model_pin: Optional[str] = None,
    web_search_force: Optional[str] = None,
    deep_research: bool = False,
    incognito: bool = False,
    attachments: Optional[List[Dict[str, Any]]] = None,
    available_documents: Optional[List[str]] = None,
    conversation_id: Optional[str] = None,
    tenant_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
    memory_store: Any = None,
) -> Dict[str, Any]:
    """
    Non-streaming adapter that consumes hybrid_search_stream to produce
    the identical QueryResponse dictionary with 100% logic alignment.
    """
    res = {
        "answer": "",
        "sources": [],
        "search_type_used": "Conversation",
        "closed_source_count": 0,
        "open_source_count": 0,
        "rewritten_query": question,
        "resume_analysis": None,
        "routing_metadata": None,
        "emitted_tool_messages": [],
    }
    async for event in hybrid_search_stream(
        question=question,
        user_id=user_id,
        search_type=search_type,
        conversation_context=conversation_context,
        filename=filename,
        model=model,
        model_pin=model_pin,
        web_search_force=web_search_force,
        deep_research=deep_research,
        incognito=incognito,
        attachments=attachments,
        available_documents=available_documents,
        conversation_id=conversation_id,
        tenant_id=tenant_id,
        workspace_id=workspace_id,
        memory_store=memory_store,
    ):
        event_type = event.get("type")
        if event_type == "metadata":
            for k in ("search_type_used", "sources", "closed_source_count", "open_source_count", "routing_metadata"):
                if k in event:
                    res[k] = event[k]
        elif event_type == "ats_card":
            res["resume_analysis"] = event.get("resume_analysis")
        elif event_type == "done":
            res["answer"] = event.get("full_answer", "")
            for k in ("sources", "search_type_used", "resume_analysis", "rewritten_query", "routing_metadata", "emitted_tool_messages"):
                if k in event and event[k] is not None:
                    res[k] = event[k]

    return res
