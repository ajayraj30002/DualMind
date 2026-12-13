import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Set, Tuple

from ..config import Config

logger = logging.getLogger(__name__)

# Curated modern Gemini models exposed to users (newest versions ranked highest)
CURATED_GEMINI_META: Dict[str, Dict[str, Any]] = {
    "gemini-3.5-flash": {
        "name": "Gemini 3.5 Flash",
        "description": "Balanced speed & intelligence · 1M context",
        "badge": "Default",
        "context_window": 1048576,
        "priority": 130,
    },
    "gemini-3.5-pro": {
        "name": "Gemini 3.5 Pro",
        "description": "Deep reasoning for coding, PDFs & analysis",
        "badge": "Reasoning",
        "context_window": 1048576,
        "priority": 125,
    },
    "gemini-3.5-flash-lite": {
        "name": "Gemini 3.5 Flash-Lite",
        "description": "Ultra-fast responses for quick chat & lookups",
        "badge": "Fast",
        "context_window": 1048576,
        "priority": 120,
    },
    "gemini-3-flash": {
        "name": "Gemini 3 Flash",
        "description": "Balanced speed & intelligence · 1M context",
        "badge": "Default",
        "context_window": 1048576,
        "priority": 115,
    },
    "gemini-3-pro": {
        "name": "Gemini 3 Pro",
        "description": "Deep reasoning for coding, PDFs & analysis",
        "badge": "Reasoning",
        "context_window": 1048576,
        "priority": 110,
    },
    "gemini-3-flash-lite": {
        "name": "Gemini 3 Flash-Lite",
        "description": "Ultra-fast responses for quick chat & lookups",
        "badge": "Fast",
        "context_window": 1048576,
        "priority": 105,
    },
    "gemini-2.5-flash": {
        "name": "Gemini 2.5 Flash",
        "description": "Balanced speed & intelligence · 1M context",
        "badge": "Default",
        "context_window": 1048576,
        "priority": 100,
    },
    "gemini-2.5-pro": {
        "name": "Gemini 2.5 Pro",
        "description": "Deep reasoning for coding, PDFs & analysis",
        "badge": "Reasoning",
        "context_window": 1048576,
        "priority": 95,
    },
    "gemini-2.5-flash-lite": {
        "name": "Gemini 2.5 Flash-Lite",
        "description": "Ultra-fast responses for quick chat & lookups",
        "badge": "Fast",
        "context_window": 1048576,
        "priority": 90,
    },
    "gemini-2.0-flash": {
        "name": "Gemini 2.0 Flash",
        "description": "Stable fast chat model · 1M context",
        "badge": "Fast",
        "context_window": 1048576,
        "priority": 80,
    },
    "gemini-2.0-flash-lite": {
        "name": "Gemini 2.0 Flash-Lite",
        "description": "Lightweight low-latency chat",
        "badge": "Fast",
        "context_window": 1048576,
        "priority": 75,
    },
}

KNOWN_MODELS_META = CURATED_GEMINI_META

# Non-chat / experimental / specialized variants excluded from the user dropdown
EXCLUDED_PATTERNS = [
    "whisper",
    "audio",
    "tts",
    "embed",
    "guard",
    "moderation",
    "vision",
    "imagen",
    "aqa",
    "image",
    "robotics",
    "computer-use",
    "live",
    "exp",
    "latest",
    "gemini-1.",
]

FALLBACK_GEMINI_MODELS = [
    {
        "id": "gemini-2.5-flash",
        "name": "Gemini 2.5 Flash",
        "description": "Balanced speed & intelligence · 1M context",
        "badge": "Default",
        "context_window": 1048576,
        "is_default": True,
        "priority": 100,
    },
    {
        "id": "gemini-2.5-pro",
        "name": "Gemini 2.5 Pro",
        "description": "Deep reasoning for coding, PDFs & analysis",
        "badge": "Reasoning",
        "context_window": 1048576,
        "is_default": False,
        "priority": 95,
    },
    {
        "id": "gemini-2.5-flash-lite",
        "name": "Gemini 2.5 Flash-Lite",
        "description": "Ultra-fast responses for quick chat & lookups",
        "badge": "Fast",
        "context_window": 1048576,
        "is_default": False,
        "priority": 90,
    },
]

FALLBACK_MODELS = FALLBACK_GEMINI_MODELS

_VERSION_RE = re.compile(r"gemini-(\d+)(?:\.(\d+))?", re.IGNORECASE)


def parse_gemini_version(model_id: str) -> Tuple[int, int]:
    m = _VERSION_RE.search(model_id or "")
    if not m:
        return (0, 0)
    return (int(m.group(1)), int(m.group(2) or 0))


def _model_tier_bucket(model_id: str) -> str:
    low = (model_id or "").lower()
    if "lite" in low:
        return "lite"
    if "pro" in low:
        return "pro"
    return "flash"


class ModelService:
    def __init__(self, ttl_seconds: int = 300):
        self.ttl_seconds = ttl_seconds
        self._cached_models: List[Dict[str, Any]] = []
        self._last_fetched: float = 0
        self._default_model = Config.LLM_MODEL or "gemini-2.5-flash"
        self._unavailable_models: Set[str] = set()
        self._model_replacements: Dict[str, str] = {}

    def _is_chat_model(self, model_id: str) -> bool:
        if model_id in self._unavailable_models:
            return False
        low = model_id.lower()
        for p in EXCLUDED_PATTERNS:
            if p in low:
                return False
        return True

    def mark_model_unavailable(self, model_id: str, replacement: Optional[str] = None) -> None:
        """Blacklist a deprecated/rejected model at runtime and promote its active replacement."""
        if not model_id:
            return
        clean = model_id.strip()
        self._unavailable_models.add(clean)
        if replacement:
            repl = replacement.strip()
            if repl.startswith("models/"):
                repl = repl[len("models/"):]
            if repl and repl != clean and repl not in self._unavailable_models:
                self._model_replacements[clean] = repl
                if not any(m["id"] == repl for m in self._cached_models):
                    self._cached_models.append(self._format_model_meta({"id": repl}))

        self._cached_models = [m for m in self._cached_models if m["id"] != clean]
        self._cached_models.sort(key=lambda x: x["priority"], reverse=True)
        if self._cached_models and not any(m.get("is_default") for m in self._cached_models):
            self._cached_models[0]["is_default"] = True
            self._cached_models[0]["badge"] = "Default"

    def _format_model_meta(self, model_obj: Dict[str, Any]) -> Dict[str, Any]:
        m_id = model_obj.get("id", "")
        ctx = model_obj.get("context_window")

        known = CURATED_GEMINI_META.get(m_id)
        if known:
            name = known["name"]
            desc = known["description"]
            badge = known.get("badge")
            priority = known.get("priority", 0)
            ctx = ctx or known.get("context_window")
        else:
            maj, min_v = parse_gemini_version(m_id)
            bucket = _model_tier_bucket(m_id)
            parts = m_id.replace("_", "-").split("-")
            name = " ".join([p.capitalize() if not p.isdigit() else p for p in parts if p not in ["preview"]])
            ctx_str = f"{ctx // 1024}k context" if ctx else "1M context"
            if bucket == "pro":
                desc = f"Deep reasoning & analysis · {ctx_str}"
                badge = "Reasoning"
                tier_bonus = 5
            elif bucket == "lite":
                desc = f"Ultra-fast responses · {ctx_str}"
                badge = "Fast"
                tier_bonus = 0
            else:
                desc = f"Balanced speed & intelligence · {ctx_str}"
                badge = "Default"
                tier_bonus = 10
            priority = maj * 30 + min_v * 5 + tier_bonus

        is_default = m_id == self._default_model
        if is_default and badge != "Default":
            badge = "Default"
            priority = max(priority, 100)

        return {
            "id": m_id,
            "name": name,
            "description": desc,
            "badge": badge,
            "context_window": ctx,
            "is_default": is_default,
            "priority": priority,
        }

    def fetch_models_from_gemini(self) -> List[Dict[str, Any]]:
        api_key = Config.get_gemini_key() or Config.GEMINI_API_KEY
        if not api_key:
            return list(FALLBACK_GEMINI_MODELS)

        raw_models = []
        try:
            req = urllib.request.Request(
                f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}",
                headers={"User-Agent": "DualMind/1.0"},
            )
            with urllib.request.urlopen(req, timeout=8) as res:
                if res.status == 200:
                    body = json.loads(res.read().decode("utf-8"))
                    raw_models = body.get("models", [])
        except Exception as err:
            logger.info(f"Gemini API models list failed ({err}); using curated Gemini models.")
            return [m for m in FALLBACK_GEMINI_MODELS if m["id"] not in self._unavailable_models] or list(FALLBACK_GEMINI_MODELS)

        if not raw_models:
            return list(FALLBACK_GEMINI_MODELS)

        available_by_id: Dict[str, Dict[str, Any]] = {}
        for m in raw_models:
            name = m.get("name", "")
            m_id = name[len("models/"):] if name.startswith("models/") else name
            if not m_id:
                continue
            methods = m.get("supportedGenerationMethods", [])
            if "generateContent" not in methods:
                continue
            if "gemini" not in m_id.lower() or not self._is_chat_model(m_id):
                continue
            if re.search(r"-(\d{3}|\d{2}-\d{2})$", m_id):
                continue
            available_by_id[m_id] = m

        # Pick the highest active version per tier bucket (flash / pro / lite)
        # Prefer stable non-preview GA models over preview when in the same version.
        best_by_bucket: Dict[str, Tuple[Tuple[int, int, int], str]] = {}
        for mid in available_by_id:
            maj, min_v = parse_gemini_version(mid)
            if maj < 2:
                continue
            bucket = _model_tier_bucket(mid)
            is_ga = 0 if "preview" in mid.lower() else 1
            rank = (maj, min_v, is_ga)
            if bucket not in best_by_bucket or rank > best_by_bucket[bucket][0]:
                best_by_bucket[bucket] = (rank, mid)

        curated: List[Dict[str, Any]] = []
        for bucket in ("flash", "pro", "lite"):
            if bucket in best_by_bucket:
                mid = best_by_bucket[bucket][1]
                curated.append(
                    self._format_model_meta({
                        "id": mid,
                        "context_window": available_by_id[mid].get("inputTokenLimit"),
                    })
                )

        # Include promoted runtime replacements if not yet listed cleanly
        for repl in self._model_replacements.values():
            if repl not in self._unavailable_models and not any(m["id"] == repl for m in curated):
                curated.append(self._format_model_meta({"id": repl}))

        curated.sort(key=lambda x: x["priority"], reverse=True)
        for idx, item in enumerate(curated):
            item["is_default"] = idx == 0
            if idx == 0:
                item["badge"] = "Default"
        return curated or list(FALLBACK_GEMINI_MODELS)

    def get_models(self, force_refresh: bool = False) -> Dict[str, Any]:
        now = time.time()
        if force_refresh or not self._cached_models or (now - self._last_fetched > self.ttl_seconds):
            try:
                has_gemini = bool(Config.get_gemini_key() or Config.GEMINI_API_KEY)
                models = self.fetch_models_from_gemini() if has_gemini else list(FALLBACK_GEMINI_MODELS)
                self._cached_models = models
                self._last_fetched = now
            except Exception as e:
                logger.error(f"Error refreshing models: {e}")
                if not self._cached_models:
                    self._cached_models = list(FALLBACK_GEMINI_MODELS)

        default_id = next((m["id"] for m in self._cached_models if m.get("is_default")), self._default_model)

        model_list = [
            {
                "id": "auto",
                "name": "Auto",
                "description": "Routes each query to the optimal model",
                "badge": "Smart",
                "is_default": False,
            }
        ] + self._cached_models

        return {
            "default": default_id,
            "models": model_list,
            "cached_at": self._last_fetched,
        }

    def resolve_model(self, requested_model: Optional[str]) -> str:
        """Resolve a user-provided model ID or 'auto' to a valid active Gemini model."""
        tiers = self.get_tier_mapping()
        if not requested_model or requested_model.strip().lower() == "auto":
            return tiers["balanced_flagship"]

        req = requested_model.strip().lower()
        if req in self._model_replacements:
            return self._model_replacements[req]
        if "1.5-pro" in req or "2.5-pro" in req or "3.5-pro" in req:
            return tiers["deep_reasoning"]
        if "1.5-flash" in req or req in ("gemini-2.5-flash", "gemini-3.5-flash"):
            return tiers["balanced_flagship"]
        if "flash-lite" in req or "lite" in req:
            return tiers["fast_workhorse"]

        models = self.get_models()["models"]
        for m in models:
            if m["id"] != "auto" and (m["id"].lower() == req or m["name"].lower() == req):
                return m["id"]

        return tiers["balanced_flagship"]

    def get_tier_mapping(self) -> Dict[str, str]:
        """Return active Google Gemini model IDs for each routing tier."""
        available = [m["id"] for m in self._cached_models if m["id"] not in self._unavailable_models]

        def _pick(env_key: str, preferences: List[str]) -> str:
            override = os.getenv(env_key)
            if override and override not in self._unavailable_models:
                return override
            if available:
                # Prefer highest available candidate matching tier preferences
                for cand in preferences:
                    if cand in available:
                        return cand
                return available[0]
            # Cold-start baseline before /models populates, honoring runtime replacements
            for cand in preferences:
                if cand in self._model_replacements:
                    repl = self._model_replacements[cand]
                    if repl not in self._unavailable_models:
                        return repl
                if cand not in self._unavailable_models:
                    return cand
            return preferences[0]

        return {
            "fast_workhorse": _pick(
                "TIER_FAST_MODEL",
                ["gemini-3.5-flash-lite", "gemini-3-flash-lite", "gemini-2.5-flash-lite", "gemini-3.5-flash", "gemini-2.5-flash", "gemini-2.0-flash-lite"]
                if available
                else ["gemini-2.5-flash-lite", "gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash-lite"],
            ),
            "balanced_flagship": _pick(
                "TIER_BALANCED_MODEL",
                ["gemini-3.5-flash", "gemini-3-flash", "gemini-2.5-flash", "gemini-2.0-flash", "gemini-3.5-pro", "gemini-2.5-pro"]
                if available
                else ["gemini-2.5-flash", "gemini-3.5-flash", "gemini-2.0-flash", "gemini-2.5-pro"],
            ),
            "deep_reasoning": _pick(
                "TIER_REASONING_MODEL",
                ["gemini-3.5-pro", "gemini-3-pro", "gemini-2.5-pro", "gemini-3.5-flash", "gemini-2.5-flash"]
                if available
                else ["gemini-2.5-pro", "gemini-3.5-pro", "gemini-2.5-flash"],
            ),
            "vision_capable": _pick(
                "TIER_VISION_MODEL",
                ["gemini-3.5-flash", "gemini-3-flash", "gemini-2.5-flash", "gemini-2.0-flash", "gemini-2.5-pro"]
                if available
                else ["gemini-2.5-flash", "gemini-3.5-flash", "gemini-2.0-flash", "gemini-2.5-pro"],
            ),
        }

    def resolve_tier_model(
        self,
        model_tier: str = "balanced_flagship",
        requested_model: Optional[str] = None,
        model_pin: Optional[str] = None,
        requires_vision: bool = False,
    ) -> str:
        """
        Resolve the concrete LLM model ID from:
          1. Explicit Stage 0 `model_pin` (e.g., 'reasoning', 'fast', 'flagship', or model ID)
          2. Explicit user-selected `requested_model` (if not None/'auto')
          3. Vision enforcement (if image attachment present)
          4. Router-selected `model_tier` ('fast_workhorse', 'balanced_flagship', 'deep_reasoning')
        """
        tiers = self.get_tier_mapping()

        pin_aliases = {
            "fast": "fast_workhorse",
            "fast_workhorse": "fast_workhorse",
            "instant": "fast_workhorse",
            "lite": "fast_workhorse",
            "balanced": "balanced_flagship",
            "balanced_flagship": "balanced_flagship",
            "flagship": "balanced_flagship",
            "reasoning": "deep_reasoning",
            "deep_reasoning": "deep_reasoning",
            "deep": "deep_reasoning",
            "pro": "deep_reasoning",
        }

        if model_pin:
            norm_pin = model_pin.strip().lower()
            if norm_pin in pin_aliases:
                return tiers[pin_aliases[norm_pin]]
            return self.resolve_model(model_pin)

        if requested_model and requested_model.strip().lower() != "auto":
            return self.resolve_model(requested_model)

        if requires_vision:
            return tiers["vision_capable"]

        return tiers.get(model_tier, tiers["balanced_flagship"])


model_service = ModelService()
