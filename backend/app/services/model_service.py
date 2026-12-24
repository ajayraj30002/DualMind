import json
import logging
import os
import re
import threading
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
    "carbon",
    "deep-research",
    "think",
    "learnlm",
    "nano",
    "gemma",
    "customtools",
    "transcribe",
    "omni",
    "argon",
    "neon",
    "helium",
    "hydrogen",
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
    def __init__(self, ttl_seconds: Optional[int] = None):
        self.ttl_seconds = int(ttl_seconds if ttl_seconds is not None else getattr(Config, "MODEL_CATALOG_TTL_SECONDS", 3600))
        self._cached_models: List[Dict[str, Any]] = []
        self._bucket_pools: Dict[str, List[str]] = {"flash": [], "pro": [], "lite": []}
        self._last_fetched: float = 0
        self._default_model = Config.LLM_MODEL or "gemini-2.5-flash"
        self._unavailable_models: Set[str] = set()
        self._model_replacements: Dict[str, str] = {}
        self._model_cooldowns: Dict[str, float] = {}
        self._probe_cache: Dict[str, Tuple[float, Optional[bool]]] = {}
        self._fetching: bool = False

    @staticmethod
    def parse_retry_after_seconds(err_text: str, default: float = 30.0) -> float:
        """Extract Google's 'Please retry in X.Xs' delay from a 429 error body."""
        m = re.search(r"retry\s+in\s+([\d.]+)\s*s", err_text or "", re.IGNORECASE)
        if m:
            try:
                val = float(m.group(1))
                return max(5.0, min(120.0, val + 1.0))
            except ValueError:
                pass
        return float(default)

    def mark_model_cooldown(self, model_id: str, retry_after_seconds: float = 30.0) -> None:
        """Put a transiently rate-limited model into temporary cooldown."""
        if not model_id:
            return
        clean = model_id.strip()
        delay = max(1.0, min(180.0, float(retry_after_seconds)))
        self._model_cooldowns[clean] = max(
            self._model_cooldowns.get(clean, 0.0),
            time.time() + delay,
        )

    def is_model_in_cooldown(self, model_id: str) -> bool:
        """Check if a model is currently in rate-limit cooldown, evicting expired entries."""
        if not model_id:
            return False
        clean = model_id.strip()
        expiry = self._model_cooldowns.get(clean)
        if expiry is None:
            return False
        if time.time() >= expiry:
            self._model_cooldowns.pop(clean, None)
            return False
        return True

    def mark_model_healthy(self, model_id: str) -> None:
        """Clear cooldown for a model after a successful response."""
        if model_id:
            self._model_cooldowns.pop(model_id.strip(), None)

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

    def _probe_model_working(self, model_id: str, api_key: str) -> Optional[bool]:
        """
        Verify via a 1-token :generateContent probe that `model_id` is actually runnable
        on `api_key`. Returns True (working), False (model unusable/quota=0/404/timeout),
        or None (inconclusive — key invalid / offline / transient 429).
        """
        now = time.time()
        cached = self._probe_cache.get(model_id)
        if cached and (now - cached[0] < 600.0):
            return cached[1]

        payload = json.dumps({
            "contents": [{"role": "user", "parts": [{"text": "ok"}]}],
            "generationConfig": {"maxOutputTokens": 1, "temperature": 0.0},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "DualMind/1.0",
                "x-goog-api-key": api_key,
            },
            method="POST",
        )
        result: Optional[bool]
        try:
            with urllib.request.urlopen(req, timeout=4.5) as res:
                result = (res.status == 200)
        except urllib.error.HTTPError as http_err:
            try:
                err_body = http_err.read().decode("utf-8", errors="ignore").lower()
            except Exception:
                err_body = ""
            if http_err.code == 401 or "api key not valid" in err_body:
                return None
            if http_err.code in (403, 404) or any(
                m in err_body
                for m in (
                    "not found",
                    "no longer available",
                    "deprecated",
                    "not supported",
                    "does not exist",
                    "limit: 0",
                    "not enabled",
                    "permission denied",
                )
            ):
                result = False
            elif http_err.code == 400:
                result = False
            else:
                # Transient 429/503 busy — do not permanently reject
                result = None
        except TimeoutError:
            result = False
        except Exception:
            # Network offline / mocked transport error -> inconclusive
            return None

        self._probe_cache[model_id] = (now, result)
        return result

    def fetch_models_from_gemini(self) -> List[Dict[str, Any]]:
        api_key = Config.get_gemini_key() or Config.GEMINI_API_KEY
        if not api_key:
            return list(FALLBACK_GEMINI_MODELS)

        raw_models = []
        try:
            req = urllib.request.Request(
                "https://generativelanguage.googleapis.com/v1beta/models",
                headers={"User-Agent": "DualMind/1.0", "x-goog-api-key": api_key},
            )
            with urllib.request.urlopen(req, timeout=8) as res:
                if res.status == 200:
                    body = json.loads(res.read().decode("utf-8"))
                    raw_models = body.get("models", [])
        except Exception as err:
            from ..config import sanitize_error_message
            logger.info(f"Gemini API models list failed ({sanitize_error_message(err)}); using curated Gemini models.")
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

        # Rank all active candidates per tier bucket (flash / pro / lite)
        # Prefer explicit tier-matching names, GA over preview, and in free-tier mode avoid
        # prioritizing tight-RPM newer 3.6+ Flash variants ahead of proven 2.5/3.5 workhorses.
        tier_mode = getattr(Config, "GEMINI_TIER_MODE", "free")
        bucket_candidates: Dict[str, List[Tuple[Tuple[int, int, int, int, int], str]]] = {
            "flash": [],
            "pro": [],
            "lite": [],
        }
        for mid in available_by_id:
            maj, min_v = parse_gemini_version(mid)
            if maj < 2:
                continue
            bucket = _model_tier_bucket(mid)
            low_mid = mid.lower()
            is_ga = 0 if "preview" in low_mid else 1
            matches_bucket_name = 1 if (
                (bucket == "flash" and "flash" in low_mid)
                or (bucket == "pro" and "pro" in low_mid)
                or (bucket == "lite" and "lite" in low_mid)
            ) else 0
            # On Free Tier, newer >3.5 flash models (e.g. 3.8-flash) often have stricter RPM caps (5 RPM);
            # prefer GA workhorse generations first and keep 3.6+ as same-bucket fallbacks.
            quota_friendly = 1
            if tier_mode == "free" and bucket == "flash" and (maj > 3 or (maj == 3 and min_v >= 6)):
                quota_friendly = 0
            rank = (matches_bucket_name, quota_friendly, is_ga, maj, min_v)
            bucket_candidates[bucket].append((rank, mid))

        for bucket in bucket_candidates:
            bucket_candidates[bucket].sort(key=lambda item: item[0], reverse=True)

        # Concurrently probe top candidates in each tier so FE & Auto router only expose working models
        to_probe: List[str] = []
        for bucket in ("flash", "pro", "lite"):
            for _, mid in bucket_candidates[bucket][:4]:
                if mid not in to_probe:
                    to_probe.append(mid)

        probe_results: Dict[str, Optional[bool]] = {}
        if to_probe:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(6, len(to_probe))) as pool:
                futs = {mid: pool.submit(self._probe_model_working, mid, api_key) for mid in to_probe}
                for mid, fut in futs.items():
                    try:
                        probe_results[mid] = fut.result()
                    except Exception:
                        probe_results[mid] = None

        curated: List[Dict[str, Any]] = []
        new_pools: Dict[str, List[str]] = {"flash": [], "pro": [], "lite": []}
        for bucket in ("flash", "pro", "lite"):
            verified_true: List[str] = []
            inconclusive: List[str] = []
            for _, mid in bucket_candidates[bucket]:
                status_ok = probe_results.get(mid)
                if status_ok is False:
                    self._unavailable_models.add(mid)
                    continue
                if status_ok is True:
                    verified_true.append(mid)
                else:
                    inconclusive.append(mid)

            # Proven 200-OK models strictly outrank rate-limited/unprobed (None) candidates
            ordered_pool = verified_true + inconclusive
            new_pools[bucket] = [m for m in ordered_pool if m not in self._unavailable_models]

            chosen_mid = new_pools[bucket][0] if new_pools[bucket] else None
            if chosen_mid:
                curated.append(
                    self._format_model_meta({
                        "id": chosen_mid,
                        "context_window": available_by_id[chosen_mid].get("inputTokenLimit"),
                    })
                )

        # Include promoted runtime replacements if not yet listed cleanly
        for repl in self._model_replacements.values():
            if repl not in self._unavailable_models:
                rb = _model_tier_bucket(repl)
                if repl not in new_pools[rb]:
                    new_pools[rb].insert(0, repl)
                if not any(m["id"] == repl for m in curated):
                    curated.append(self._format_model_meta({"id": repl}))

        self._bucket_pools = new_pools

        curated.sort(key=lambda x: x["priority"], reverse=True)
        # Prefer the explicit Flash model as Default rather than Pro/Lite when present
        default_idx = next(
            (i for i, item in enumerate(curated) if _model_tier_bucket(item["id"]) == "flash"),
            0,
        )
        for idx, item in enumerate(curated):
            item["is_default"] = (idx == default_idx)
            if idx == default_idx:
                item["badge"] = "Default"
        return curated or list(FALLBACK_GEMINI_MODELS)

    def get_models(self, force_refresh: bool = False) -> Dict[str, Any]:
        now = time.time()
        if (force_refresh or not self._cached_models or (now - self._last_fetched > self.ttl_seconds)) and not self._fetching:
            self._fetching = True
            try:
                has_gemini = bool(Config.get_gemini_key() or Config.GEMINI_API_KEY)
                models = self.fetch_models_from_gemini() if has_gemini else list(FALLBACK_GEMINI_MODELS)
                self._cached_models = models
                self._last_fetched = now
            except Exception as e:
                logger.error(f"Error refreshing models: {e}")
                if not self._cached_models:
                    self._cached_models = list(FALLBACK_GEMINI_MODELS)
            finally:
                self._fetching = False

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

        # Exact match against active available models on the API key takes priority
        available_models = [
            m for m in self._cached_models
            if m["id"] != "auto" and m["id"] not in self._unavailable_models
        ]
        for m in available_models:
            if m["id"].lower() == req or m["name"].lower() == req:
                return m["id"]

        if "1.5-pro" in req or "2.5-pro" in req or "3.5-pro" in req or "pro" in req:
            return tiers["deep_reasoning"]
        if "flash-lite" in req or "lite" in req:
            return tiers["fast_workhorse"]
        if "1.5-flash" in req or "flash" in req:
            return tiers["balanced_flagship"]

        return tiers["balanced_flagship"]

    def get_tier_mapping(self) -> Dict[str, str]:
        """Return active, verified Google Gemini model IDs for each routing tier (non-blocking)."""
        if (
            not self._cached_models
            and not self._fetching
            and os.getenv("DISABLE_MODEL_WARMUP", "false").lower() != "true"
            and (Config.get_gemini_key() or Config.GEMINI_API_KEY)
        ):
            def _bg_refresh() -> None:
                try:
                    self.get_models()
                except Exception:
                    pass

            threading.Thread(target=_bg_refresh, daemon=True).start()

        available = [m["id"] for m in self._cached_models if m["id"] not in self._unavailable_models]

        def _pool_for_bucket(bucket_name: str) -> List[str]:
            # Only rely on _bucket_pools when it matches the currently active _cached_models catalog
            # (or when _cached_models hasn't been populated manually by tests).
            pool = [
                mid for mid in (self._bucket_pools.get(bucket_name) or [])
                if mid not in self._unavailable_models
            ]
            pool_usable = [
                mid for mid in pool
                if (not available) or (mid in available) or any(_model_tier_bucket(a) == bucket_name for a in available)
            ]
            merged: List[str] = list(pool_usable) if available else list(pool)
            for mid in available:
                if _model_tier_bucket(mid) == bucket_name and mid not in merged:
                    merged.append(mid)
            # Prefer non-cooled models first, retaining cooled ones only as last resort
            healthy = [m for m in merged if not self.is_model_in_cooldown(m)]
            cooled = [m for m in merged if self.is_model_in_cooldown(m)]
            return healthy + cooled

        def _pick_by_bucket(env_key: str, target_bucket: str, fallback_prefs: List[str]) -> str:
            override = os.getenv(env_key)
            if override and override not in self._unavailable_models:
                if not available or override in available:
                    return override
            target_pool = _pool_for_bucket(target_bucket)
            if target_pool:
                return target_pool[0]
            if available:
                # Degrade across healthy buckets: pro->flash->lite, lite->flash, flash->lite
                degrade_order = (
                    ("flash", "lite") if target_bucket == "pro"
                    else (("flash", "pro") if target_bucket == "lite" else ("lite", "pro"))
                )
                for fb_bucket in degrade_order:
                    fb_pool = _pool_for_bucket(fb_bucket)
                    if fb_pool:
                        return fb_pool[0]
                return available[0]
            # Cold-start offline fallback honoring runtime replacements and cooldowns
            healthy_fb: List[str] = []
            cooled_fb: List[str] = []
            for cand in fallback_prefs:
                resolved = cand
                if cand in self._model_replacements:
                    repl = self._model_replacements[cand]
                    if repl not in self._unavailable_models:
                        resolved = repl
                if resolved in self._unavailable_models:
                    continue
                if self.is_model_in_cooldown(resolved):
                    cooled_fb.append(resolved)
                else:
                    healthy_fb.append(resolved)
            if healthy_fb:
                return healthy_fb[0]
            if cooled_fb:
                return cooled_fb[0]
            return fallback_prefs[0]

        balanced = _pick_by_bucket(
            "TIER_BALANCED_MODEL",
            "flash",
            ["gemini-2.5-flash", "gemini-3.5-flash", "gemini-2.0-flash", "gemini-2.5-pro"],
        )
        fast = _pick_by_bucket(
            "TIER_FAST_MODEL",
            "lite",
            ["gemini-2.5-flash-lite", "gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash-lite"],
        )
        reasoning = _pick_by_bucket(
            "TIER_REASONING_MODEL",
            "pro",
            ["gemini-2.5-pro", "gemini-3.5-pro", "gemini-2.5-flash"],
        )
        vision = _pick_by_bucket(
            "TIER_VISION_MODEL",
            "flash",
            [balanced, "gemini-2.5-flash", "gemini-3.5-flash", "gemini-2.5-pro"],
        )

        return {
            "fast_workhorse": fast,
            "balanced_flagship": balanced,
            "deep_reasoning": reasoning,
            "vision_capable": vision,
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

    def get_bucket_pool(self, bucket: str) -> List[str]:
        """Return ordered non-unavailable models in a bucket, prioritizing non-cooled ones."""
        available = [m["id"] for m in self._cached_models if m["id"] not in self._unavailable_models]
        raw_pool = list(self._bucket_pools.get(bucket) or [])
        merged: List[str] = []
        # If tests populated _cached_models directly without refresh, respect _cached_models first
        if available:
            for m in available:
                if _model_tier_bucket(m) == bucket and m not in merged:
                    merged.append(m)
            for m in raw_pool:
                if m not in merged and m not in self._unavailable_models:
                    # Only include unexposed same-bucket pool members when _bucket_pools matches the active catalog
                    all_pool_members = {p for lst in self._bucket_pools.values() for p in lst}
                    if all(a in all_pool_members for a in available):
                        merged.append(m)
        else:
            merged = [m for m in raw_pool if m not in self._unavailable_models]
        healthy = [m for m in merged if not self.is_model_in_cooldown(m)]
        cooled = [m for m in merged if self.is_model_in_cooldown(m)]
        return healthy + cooled

    def get_fallback_cascade(
        self,
        primary_model: Optional[str] = None,
        tier: Optional[str] = None,
        max_candidates: int = 8,
    ) -> List[str]:
        """
        Build an ordered same-bucket -> cross-bucket fallback list, pushing any models
        currently in 429 cooldown to the end (and excluding unavailable models).
        """
        tiers = self.get_tier_mapping()
        resolved_primary = primary_model or tiers.get(tier or "balanced_flagship", tiers["balanced_flagship"])
        if resolved_primary in self._model_replacements:
            resolved_primary = self._model_replacements[resolved_primary]

        start_bucket = _model_tier_bucket(resolved_primary)
        if tier == "fast_workhorse":
            start_bucket = "lite"
        elif tier == "deep_reasoning" and start_bucket == "pro":
            start_bucket = "pro"

        if start_bucket == "pro":
            bucket_order = ("pro", "flash", "lite")
        elif start_bucket == "lite":
            bucket_order = ("lite", "flash", "pro")
        else:
            bucket_order = ("flash", "lite", "pro")

        healthy: List[str] = []
        cooled: List[str] = []

        def _add(mid: str) -> None:
            if not mid or mid == "auto" or mid in self._unavailable_models:
                return
            if mid in healthy or mid in cooled:
                return
            if self.is_model_in_cooldown(mid):
                cooled.append(mid)
            else:
                healthy.append(mid)

        _add(resolved_primary)
        for b in bucket_order:
            for mid in self.get_bucket_pool(b):
                _add(mid)

        return (healthy + cooled)[:max_candidates]


model_service = ModelService()
