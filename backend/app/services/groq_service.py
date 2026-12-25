"""Lightweight Groq adapter dedicated to fast, low-token utility tasks."""
from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional

import httpx

from ..config import Config, sanitize_error_message

logger = logging.getLogger(__name__)

_GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
_GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"

# Compact, fast chat models preferred for utility tasks on Groq Free Tier
_PREFERRED_GROQ_MODELS = (
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
    "qwen/qwen3-32b",
    "qwen/qwen3.8-27b",
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
)

_EXCLUDED_GROQ_PATTERNS = (
    "whisper",
    "orpheus",
    "playai",
    "tts",
    "guard",
    "safeguard",
    "embed",
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_RETRY_AFTER_RE = re.compile(
    r"try\s+again\s+in\s+(?:(\d+)\s*h)?\s*(?:(\d+)\s*m)?\s*([\d.]+)\s*s",
    re.IGNORECASE,
)


def _rank_groq_model(model_id: str) -> tuple:
    low = (model_id or "").lower()
    if low in _PREFERRED_GROQ_MODELS:
        return (1, len(_PREFERRED_GROQ_MODELS) - _PREFERRED_GROQ_MODELS.index(low))
    if "20b" in low or "8b" in low or "instant" in low or "scout" in low:
        return (0, 2)
    return (0, 1)


class GroqService:
    """Dedicated adapter for small, low-token Groq tasks (auto-titling, extraction, planning)."""

    def __init__(self, ttl_seconds: int = 3600) -> None:
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._client: Optional[httpx.Client] = None
        self._cached_models: List[str] = []
        self._last_fetched: float = 0.0
        self._cooldowns: Dict[str, float] = {}
        self._unavailable: set[str] = set()

    @staticmethod
    def _get_api_key() -> Optional[str]:
        return getattr(Config, "GROQ_API_KEY", None)

    def is_configured(self) -> bool:
        return bool(self._get_api_key())

    def _get_client(self) -> httpx.Client:
        with self._lock:
            if self._client is None or self._client.is_closed:
                self._client = httpx.Client(
                    timeout=httpx.Timeout(connect=3.5, read=8.0, write=5.0, pool=3.5),
                    limits=httpx.Limits(max_keepalive_connections=6, max_connections=12, keepalive_expiry=60.0),
                )
            return self._client

    def _is_cooled_down(self, model_id: str) -> bool:
        now = time.time()
        with self._lock:
            exp = self._cooldowns.get(model_id)
            if exp is None:
                return False
            if now >= exp:
                self._cooldowns.pop(model_id, None)
                return False
            return True

    def _mark_cooldown(self, model_id: str, delay_seconds: float) -> None:
        clamped = max(5.0, min(86400.0, float(delay_seconds)))
        with self._lock:
            self._cooldowns[model_id] = max(self._cooldowns.get(model_id, 0.0), time.time() + clamped)

    def _parse_retry_delay(self, resp: httpx.Response, err_msg: str) -> float:
        ra = resp.headers.get("retry-after") or resp.headers.get("x-ratelimit-reset-requests") or ""
        m = _RETRY_AFTER_RE.search(err_msg or "")
        if m:
            try:
                return float(m.group(1) or 0) * 3600 + float(m.group(2) or 0) * 60 + float(m.group(3) or 0) + 1.0
            except ValueError:
                pass
        if ra:
            m_ra = re.match(r"^\s*([\d.]+)\s*$", ra)
            if m_ra:
                return max(5.0, float(m_ra.group(1)) + 1.0)
        if "tokens per day" in (err_msg or "").lower() or "requests per day" in (err_msg or "").lower():
            return 3600.0
        return 30.0

    def get_candidate_models(self, api_key: Optional[str] = None) -> List[str]:
        key = api_key or self._get_api_key()
        if not key:
            return []

        now = time.time()
        discovered: List[str] = []
        with self._lock:
            if self._cached_models and (now - self._last_fetched < self.ttl_seconds):
                discovered = list(self._cached_models)

        if not discovered:
            try:
                resp = self._get_client().get(
                    _GROQ_MODELS_URL,
                    headers={"Authorization": f"Bearer {key}"},
                    timeout=5.0,
                )
                if resp.status_code == 200:
                    raw = resp.json().get("data") or []
                    for item in raw:
                        mid = (item.get("id") or "").strip()
                        low = mid.lower()
                        if not mid or item.get("active") is False:
                            continue
                        if any(ex in low for ex in _EXCLUDED_GROQ_PATTERNS):
                            continue
                        discovered.append(mid)
                    discovered = sorted(set(discovered), key=_rank_groq_model, reverse=True)
                    with self._lock:
                        if discovered:
                            self._cached_models = list(discovered)
                            self._last_fetched = now
            except Exception as exc:
                logger.debug("Groq model list failed: %s", sanitize_error_message(exc))

        if not discovered:
            discovered = list(_PREFERRED_GROQ_MODELS)

        ordered: List[str] = []
        configured_model = getattr(Config, "GROQ_MODEL", None)
        if configured_model and configured_model not in self._unavailable:
            ordered.append(configured_model)
        for m in discovered:
            if m not in self._unavailable and m not in ordered:
                ordered.append(m)

        healthy = [m for m in ordered if not self._is_cooled_down(m)]
        cooled = [m for m in ordered if self._is_cooled_down(m)]
        return healthy + cooled

    def call_groq_small(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 256,
        timeout: float = 6.0,
        json_mode: bool = False,
    ) -> Optional[str]:
        """Run a small, fast utility prompt strictly against Groq. Returns None if unavailable/failed."""
        api_key = self._get_api_key()
        if not api_key:
            return None

        candidates = self.get_candidate_models(api_key=api_key)[:4]
        if not candidates:
            return None

        client = self._get_client()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        for model_id in candidates:
            payload: Dict[str, Any] = {
                "model": model_id,
                "messages": messages,
                "temperature": float(temperature),
                "max_tokens": int(max_tokens),
            }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            try:
                resp = client.post(_GROQ_CHAT_URL, headers=headers, json=payload, timeout=timeout)
                if resp.status_code == 200:
                    choices = resp.json().get("choices") or []
                    if choices:
                        raw_txt = ((choices[0].get("message") or {}).get("content") or "").strip()
                        cleaned = _THINK_BLOCK_RE.sub("", raw_txt).strip()
                        if cleaned:
                            with self._lock:
                                self._cooldowns.pop(model_id, None)
                            return cleaned
                elif resp.status_code in (401, 403):
                    logger.warning("Groq authentication error (%s)", resp.status_code)
                    return None
                elif resp.status_code == 404:
                    with self._lock:
                        self._unavailable.add(model_id)
                elif resp.status_code == 429:
                    try:
                        err_msg = (resp.json().get("error") or {}).get("message") or ""
                    except Exception:
                        err_msg = resp.text[:200]
                    self._mark_cooldown(model_id, self._parse_retry_delay(resp, err_msg))
                elif resp.status_code == 400 and json_mode:
                    # Retry once without response_format if a compact model rejects json_object
                    payload.pop("response_format", None)
                    retry = client.post(_GROQ_CHAT_URL, headers=headers, json=payload, timeout=timeout)
                    if retry.status_code == 200:
                        choices = retry.json().get("choices") or []
                        if choices:
                            raw_txt = ((choices[0].get("message") or {}).get("content") or "").strip()
                            cleaned = _THINK_BLOCK_RE.sub("", raw_txt).strip()
                            if cleaned:
                                return cleaned
            except Exception as exc:
                logger.debug("Groq call failed (%s): %s", model_id, sanitize_error_message(exc))
                continue

        return None

    @staticmethod
    def _sanitize_title(raw_title: Optional[str]) -> Optional[str]:
        if not raw_title:
            return None
        txt = raw_title.strip().splitlines()[0].strip()
        txt = re.sub(r"^(?:title|chat title)\s*[:\-]\s*", "", txt, flags=re.IGNORECASE)
        txt = re.sub(r"^[\"'`*_#\-\u2022\s]+|[\"'`*_#.\-!?\s]+$", "", txt).strip()
        if not txt or txt.lower() in ("new chat", "new conversation", "untitled", "chat", "none"):
            return None
        if len(txt) > 48:
            cut = txt[:48].rsplit(" ", 1)[0].strip()
            txt = (cut if len(cut) >= 12 else txt[:48]).rstrip(".,:-")
        return txt or None

    def generate_chat_title(
        self,
        question: str,
        answer: str = "",
        conversation_context: Optional[str] = None,
    ) -> Optional[str]:
        """Generate a concise 3-6 word chat title strictly via Groq."""
        if not self.is_configured() or not (question or "").strip():
            return None

        snippets: List[str] = []
        if conversation_context and conversation_context.strip():
            snippets.append(f"Earlier context:\n{conversation_context.strip()[-400:]}")
        snippets.append(f"User: {question.strip()[:500]}")
        if answer and answer.strip():
            snippets.append(f"Assistant: {answer.strip()[:500]}")

        prompt = (
            "Create a clear 3 to 6 word Title Case title summarizing this conversation.\n"
            "Rules:\n"
            "- Output ONLY the title text\n"
            "- No quotes, no markdown, no prefixes, no trailing punctuation\n"
            "- Be specific to the subject/document/company discussed\n\n"
            + "\n\n".join(snippets)
        )
        raw = self.call_groq_small(
            system_prompt="You write crisp 3-6 word chat sidebar titles. Output only the title.",
            user_prompt=prompt,
            temperature=0.2,
            max_tokens=32,
            timeout=3.5,
        )
        return self._sanitize_title(raw)


groq_service = GroqService()
