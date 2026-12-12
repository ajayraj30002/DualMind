import os
import time
import json
import logging
import urllib.request
import urllib.error
from typing import List, Dict, Any, Optional
from ..config import Config

logger = logging.getLogger(__name__)

# Known friendly metadata mapping for models
KNOWN_MODELS_META = {
    # Google Gemini Models
    "gemini-2.0-flash": {
        "name": "Gemini 2.0 Flash",
        "description": "Fast, high intelligence · Current default",
        "badge": "Default",
        "priority": 100
    },
    "gemini-1.5-flash": {
        "name": "Gemini 1.5 Flash",
        "description": "Ultra fast responses · 1M context",
        "badge": "Fast",
        "priority": 95
    },
    "gemini-1.5-pro": {
        "name": "Gemini 1.5 Pro",
        "description": "Advanced reasoning & analysis · 2M context",
        "badge": "Reasoning",
        "priority": 90
    },
    "gemini-2.0-flash-lite": {
        "name": "Gemini 2.0 Flash-Lite",
        "description": "Cost-efficient high throughput",
        "badge": "Efficient",
        "priority": 85
    },
}

# Non-chat models to exclude from chat completions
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
]

FALLBACK_GEMINI_MODELS = [
    {
        "id": "gemini-2.0-flash",
        "name": "Gemini 2.0 Flash",
        "description": "Fast, high intelligence · Current flagship default",
        "badge": "Default",
        "context_window": 1048576,
        "is_default": True
    },
    {
        "id": "gemini-1.5-flash",
        "name": "Gemini 1.5 Flash",
        "description": "High speed responses · 1M context",
        "badge": "Fast",
        "context_window": 1048576,
        "is_default": False
    },
    {
        "id": "gemini-1.5-pro",
        "name": "Gemini 1.5 Pro",
        "description": "Advanced reasoning & analysis · 2M context",
        "badge": "Reasoning",
        "context_window": 2097152,
        "is_default": False
    },
    {
        "id": "gemini-2.0-flash-lite",
        "name": "Gemini 2.0 Flash-Lite",
        "description": "Cost-efficient high throughput",
        "badge": "Efficient",
        "context_window": 1048576,
        "is_default": False
    }
]

# Legacy alias
FALLBACK_MODELS = FALLBACK_GEMINI_MODELS


class ModelService:
    def __init__(self, ttl_seconds: int = 300):
        self.ttl_seconds = ttl_seconds
        self._cached_models: List[Dict[str, Any]] = []
        self._last_fetched: float = 0
        self._default_model = Config.LLM_MODEL or "gemini-2.0-flash"

    def _is_chat_model(self, model_id: str) -> bool:
        low = model_id.lower()
        for p in EXCLUDED_PATTERNS:
            if p in low:
                return False
        return True

    def _format_model_meta(self, model_obj: Dict[str, Any]) -> Dict[str, Any]:
        m_id = model_obj.get("id", "")
        ctx = model_obj.get("context_window")
        
        known = KNOWN_MODELS_META.get(m_id)
        if known:
            name = known["name"]
            desc = known["description"]
            badge = known.get("badge")
            priority = known.get("priority", 0)
        else:
            # Dynamic friendly name from model ID
            parts = m_id.replace("_", "-").split("-")
            name = " ".join([p.capitalize() if not p.isdigit() else p for p in parts if p not in ["preview", "it", "versatile", "instant"]])
            ctx_str = f"{ctx // 1024}k context" if ctx else "Active chat model"
            provider = "Google Gemini"
            desc = f"{ctx_str} · {provider}"
            badge = "Active"
            priority = 1

        is_default = (m_id == self._default_model)
        if is_default:
            badge = "Default"
            priority = 100

        return {
            "id": m_id,
            "name": name,
            "description": desc,
            "badge": badge,
            "context_window": ctx,
            "is_default": is_default,
            "priority": priority
        }

    def fetch_models_from_gemini(self) -> List[Dict[str, Any]]:
        api_key = Config.get_gemini_key() or Config.GEMINI_API_KEY
        if not api_key:
            return FALLBACK_GEMINI_MODELS

        raw_models = []
        try:
            req = urllib.request.Request(
                f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}",
                headers={"User-Agent": "DualMind/1.0"}
            )
            with urllib.request.urlopen(req, timeout=8) as res:
                if res.status == 200:
                    body = json.loads(res.read().decode("utf-8"))
                    raw_models = body.get("models", [])
        except Exception as err:
            logger.info(f"Gemini API models list failed ({err}); using curated Gemini models.")
            return FALLBACK_GEMINI_MODELS

        if not raw_models:
            return FALLBACK_GEMINI_MODELS

        formatted = []
        for m in raw_models:
            name = m.get("name", "")
            if name.startswith("models/"):
                m_id = name[len("models/"):]
            else:
                m_id = name

            if not m_id:
                continue

            methods = m.get("supportedGenerationMethods", [])
            if "generateContent" not in methods:
                continue

            if not self._is_chat_model(m_id):
                continue

            if "gemini" not in m_id.lower():
                continue

            if any(x in m_id.lower() for x in ["embedding", "aqa", "imagen"]):
                continue

            model_obj = {
                "id": m_id,
                "context_window": m.get("inputTokenLimit")
            }
            formatted.append(self._format_model_meta(model_obj))

        # Sort by priority descending
        formatted.sort(key=lambda x: x["priority"], reverse=True)
        return formatted or FALLBACK_GEMINI_MODELS

    def get_models(self, force_refresh: bool = False) -> Dict[str, Any]:
        now = time.time()
        if force_refresh or not self._cached_models or (now - self._last_fetched > self.ttl_seconds):
            try:
                has_gemini = bool(Config.get_gemini_key() or Config.GEMINI_API_KEY)
                models = self.fetch_models_from_gemini() if has_gemini else FALLBACK_GEMINI_MODELS
                self._cached_models = models
                self._last_fetched = now
            except Exception as e:
                logger.error(f"Error refreshing models: {e}")
                if not self._cached_models:
                    self._cached_models = FALLBACK_GEMINI_MODELS

        # Always include "Auto" as the first choice
        model_list = [
            {
                "id": "auto",
                "name": "Auto",
                "description": "Let DualMind choose the best model",
                "badge": "Smart",
                "is_default": False
            }
        ] + self._cached_models

        return {
            "default": self._default_model,
            "models": model_list,
            "cached_at": self._last_fetched
        }

    def resolve_model(self, requested_model: Optional[str]) -> str:
        """Resolve a user-provided model ID or 'auto' to a valid model string for active provider."""
        if not requested_model or requested_model.lower() == "auto":
            return self._default_model

        req = requested_model.strip().lower()

        # Check against cached or fallback models
        models = self.get_models()["models"]
        for m in models:
            if m["id"].lower() == req or m["name"].lower() == req:
                return m["id"]

        return self._default_model

    def get_tier_mapping(self) -> Dict[str, str]:
        """Return concrete Google Gemini model IDs for each routing tier."""
        return {
            "fast_workhorse": os.getenv("TIER_FAST_MODEL", "gemini-2.0-flash-lite"),
            "balanced_flagship": os.getenv("TIER_BALANCED_MODEL", "gemini-2.0-flash"),
            "deep_reasoning": os.getenv("TIER_REASONING_MODEL", "gemini-1.5-pro"),
            "vision_capable": os.getenv("TIER_VISION_MODEL", "gemini-2.0-flash"),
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

