import os
import re
from typing import Any
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
_backend_env = Path(__file__).resolve().parent.parent / ".env"
if _backend_env.exists():
    load_dotenv(_backend_env)

def _clean_env(val: os.PathLike | str | None) -> str | None:
    if not val:
        return None
    cleaned = str(val).strip().strip('"').strip("'")
    return cleaned if cleaned else None

def _resolve_gemini_key() -> str | None:
    # 1. Check all standard, uppercase, and lowercase environment variable names
    candidates = [
        "GEMINI_API_KEY", "gemini_api_key",
        "GEMINI_KEY", "gemini_key",
        "GOOGLE_API_KEY", "google_api_key",
        "GOOGLE_GEMINI_API_KEY", "google_gemini_api_key",
    ]
    for name in candidates:
        val = _clean_env(os.getenv(name))
        if val:
            return val

    # 2. Dynamic search: any variable starting with AIza or containing 'gemini' in its name
    # Strictly skip GEMINI_OCR_API_KEY so main chat key stays completely isolated from OCR.
    for k, v in os.environ.items():
        if k.strip().upper() == "GEMINI_OCR_API_KEY":
            continue
        if isinstance(v, str):
            cleaned = _clean_env(v)
            if cleaned:
                if cleaned.startswith("AIza"):
                    return cleaned
                if "gemini" in k.lower() and not k.lower().startswith("npm_"):
                    return cleaned

    return None

_SECRET_PATTERNS = (
    (re.compile(r"AIza[A-Za-z0-9_\-]{16,}"), "[REDACTED_KEY]"),
    (re.compile(r"([?&]key=)[^&\s\"']+"), r"\1[REDACTED]"),
    (re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"(x-goog-api-key['\"]?\s*[:=]\s*['\"]?)[^'\"\s,}]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"(x-api-key['\"]?\s*[:=]\s*['\"]?)[^'\"\s,}]+", re.IGNORECASE), r"\1[REDACTED]"),
)


def sanitize_error_message(message: Any) -> str:
    """Redact API keys, URL key parameters, and Bearer tokens from error strings."""
    text = str(message) if message is not None else ""
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


class Config:
    @classmethod
    def get_gemini_key(cls) -> str | None:
        return _resolve_gemini_key()

    @classmethod
    def get_gemini_ocr_key(cls) -> str | None:
        return cls.GEMINI_OCR_API_KEY or _clean_env(os.getenv("GEMINI_OCR_API_KEY"))

    # Initial static resolution
    GEMINI_API_KEY = _resolve_gemini_key()
    GEMINI_OCR_API_KEY = _clean_env(os.getenv("GEMINI_OCR_API_KEY"))

    # Active LLM Provider (Google Gemini only)
    LLM_PROVIDER = "gemini"

    # API Keys
    TAVILY_API_KEY = _clean_env(os.getenv("TAVILY_API_KEY"))
    EXA_API_KEY = _clean_env(os.getenv("EXA_API_KEY"))
    COHERE_API_KEY = _clean_env(os.getenv("COHERE_API_KEY"))

    @classmethod
    def get_exa_key(cls) -> str | None:
        return cls.EXA_API_KEY or _clean_env(os.getenv("EXA_API_KEY"))
    GROQ_API_KEY = _clean_env(os.getenv("GROQ_API_KEY"))
    GROQ_MODEL = _clean_env(os.getenv("GROQ_MODEL"))
    GOOGLE_CLIENT_ID = _clean_env(os.getenv("GOOGLE_CLIENT_ID"))
    
    # Supabase
    SUPABASE_URL = _clean_env(os.getenv("SUPABASE_URL"))
    SUPABASE_ANON_KEY = _clean_env(os.getenv("SUPABASE_ANON_KEY"))
    SUPABASE_JWT_SECRET = _clean_env(os.getenv("SUPABASE_JWT_SECRET"))
    
    # JWT Settings
    JWT_SECRET_KEY = _clean_env(os.getenv("JWT_SECRET_KEY"))
    JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
    JWT_EXPIRY_MINUTES = int(os.getenv("JWT_EXPIRY_MINUTES", "60"))
    JWT_REFRESH_EXPIRY_DAYS = int(os.getenv("JWT_REFRESH_EXPIRY_DAYS", "14"))
    ALLOW_SELF_SIGNUP = os.getenv("ALLOW_SELF_SIGNUP", "false").lower() == "true"
    
    # File paths & Local PDF / OCR Pipeline
    UPLOAD_DIR = "uploads"
    LOCAL_OCR_ENABLED = os.getenv("LOCAL_OCR_ENABLED", "true").lower() == "true"
    LOCAL_OCR_DPI = int(os.getenv("LOCAL_OCR_DPI", "150"))
    LOCAL_OCR_MAX_PAGES = int(os.getenv("LOCAL_OCR_MAX_PAGES", "8"))
    LOCAL_OCR_TIMEOUT_SECONDS = float(os.getenv("LOCAL_OCR_TIMEOUT_SECONDS", "20.0"))
    ENABLE_GEMINI_PDF_FALLBACK = os.getenv("ENABLE_GEMINI_PDF_FALLBACK", "auto").lower() in ("true", "1", "yes", "auto")
    GEMINI_PDF_BATCH_PAGES = int(os.getenv("GEMINI_PDF_BATCH_PAGES", "12"))
    
    # Model settings
    EMBEDDING_MODEL = "embed-english-v3.0"

    # Default LLM model & quota tier mode ('free' | 'paid')
    LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")
    GEMINI_TIER_MODE = os.getenv("GEMINI_TIER_MODE", "free").strip().lower()
    MODEL_CATALOG_TTL_SECONDS = int(os.getenv("MODEL_CATALOG_TTL_SECONDS", "3600"))
    
    # CORS
    ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://localhost:8000").split(",")
    
    # SMTP Configuration (for email verification)
    SMTP_EMAIL = _clean_env(os.getenv("SMTP_EMAIL"))
    SMTP_APP_PASSWORD = _clean_env(os.getenv("SMTP_APP_PASSWORD"))
    SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
    SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))

    # 4-Tier Intent Classification Pipeline Settings (HF ZeroGPU aware)
    ROUTER_STAGE1_THRESHOLD = float(os.getenv("ROUTER_STAGE1_THRESHOLD", "0.92"))
    ROUTER_STAGE1_MARGIN = float(os.getenv("ROUTER_STAGE1_MARGIN", "0.15"))
    ROUTER_STAGE2_CONFIDENCE_THRESHOLD = float(os.getenv("ROUTER_STAGE2_CONFIDENCE_THRESHOLD", "0.80"))
    ROUTER_STAGE2_MULTILABEL_THRESHOLD = float(os.getenv("ROUTER_STAGE2_MULTILABEL_THRESHOLD", "0.55"))
    STAGE1_ENCODER_MODEL = os.getenv("STAGE1_ENCODER_MODEL", "BAAI/bge-small-en-v1.5")
    STAGE2_MODEL_DIR = os.getenv("STAGE2_MODEL_DIR", "models/stage2_modernbert")
    STAGE2_BASE_MODEL = os.getenv("STAGE2_BASE_MODEL", "answerdotai/ModernBERT-base")
    STAGE2_USE_ZEROGPU = os.getenv("STAGE2_USE_ZEROGPU", "false").lower() == "true"
    STAGE3_PLANNER_MODEL = os.getenv("STAGE3_PLANNER_MODEL", "")
    PROMPT_GUARD_ENABLED = os.getenv("PROMPT_GUARD_ENABLED", "true").lower() == "true"
    LAKERA_GUARD_API_KEY = _clean_env(os.getenv("LAKERA_GUARD_API_KEY"))

    # Neo4j AuraDB Cloud / GraphRAG Settings
    NEO4J_URI = _clean_env(os.getenv("NEO4J_URI"))
    NEO4J_USERNAME = _clean_env(os.getenv("NEO4J_USERNAME")) or "neo4j"
    NEO4J_PASSWORD = _clean_env(os.getenv("NEO4J_PASSWORD"))
    NEO4J_DATABASE = _clean_env(os.getenv("NEO4J_DATABASE")) or "neo4j"

    # Evolving Ontology Settings
    ONTOLOGY_SIMILARITY_THRESHOLD = float(os.getenv("ONTOLOGY_SIMILARITY_THRESHOLD", "0.82"))
    ONTOLOGY_PROMOTION_THRESHOLD = int(os.getenv("ONTOLOGY_PROMOTION_THRESHOLD", "3"))
    ONTOLOGY_STATE_PATH = os.getenv("ONTOLOGY_STATE_PATH", "uploads/ontology_registry.json")
    ONTOLOGY_LLM_EXTRACTION = os.getenv("ONTOLOGY_LLM_EXTRACTION", "true").lower() == "true"

    # Memory & Context Engine Settings
    SUPABASE_DB_URL = _clean_env(os.getenv("SUPABASE_DB_URL"))
    MEMORY_EMBEDDING_DIM = int(os.getenv("MEMORY_EMBEDDING_DIM", "384"))
    CONTEXT_HIGH_WATERMARK_TOKENS = int(os.getenv("CONTEXT_HIGH_WATERMARK_TOKENS", "24000"))
    CONTEXT_LOW_WATERMARK_TOKENS = int(os.getenv("CONTEXT_LOW_WATERMARK_TOKENS", "8000"))
    MEMORY_DIARY_MAX_TOKENS = int(os.getenv("MEMORY_DIARY_MAX_TOKENS", "1500"))
    MEMORY_DIARY_MAX_BLOCK_CHARS = int(os.getenv("MEMORY_DIARY_MAX_BLOCK_CHARS", "2500"))

    # SHA-256 Multi-Layer Cache Settings (Direct, Semantic, Retrieval, Embedding)
    DIRECT_CACHE_TTL_SECONDS = int(os.getenv("DIRECT_CACHE_TTL_SECONDS", "300"))
    DIRECT_CACHE_MAX_SIZE = int(os.getenv("DIRECT_CACHE_MAX_SIZE", "256"))
    SEMANTIC_CACHE_ENABLED = os.getenv("SEMANTIC_CACHE_ENABLED", "true").lower() == "true"
    SEMANTIC_CACHE_THRESHOLD = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.90"))
    SEMANTIC_CACHE_TTL_SECONDS = int(os.getenv("SEMANTIC_CACHE_TTL_SECONDS", "300"))
    SEMANTIC_CACHE_MAX_SIZE = int(os.getenv("SEMANTIC_CACHE_MAX_SIZE", "256"))
    RETRIEVAL_CACHE_TTL_SECONDS = int(os.getenv("RETRIEVAL_CACHE_TTL_SECONDS", "300"))
    RETRIEVAL_CACHE_MAX_SIZE = int(os.getenv("RETRIEVAL_CACHE_MAX_SIZE", "512"))
    EMBEDDING_CACHE_TTL_SECONDS = int(os.getenv("EMBEDDING_CACHE_TTL_SECONDS", "3600"))
    EMBEDDING_CACHE_MAX_SIZE = int(os.getenv("EMBEDDING_CACHE_MAX_SIZE", "2048"))

    @classmethod
    def get_google_client_id(cls) -> str:
        return cls.GOOGLE_CLIENT_ID or _clean_env(os.getenv("GOOGLE_CLIENT_ID"))

    @classmethod
    def is_neo4j_configured(cls) -> bool:
        return bool(
            (cls.NEO4J_URI or _clean_env(os.getenv("NEO4J_URI")))
            and (cls.NEO4J_PASSWORD or _clean_env(os.getenv("NEO4J_PASSWORD")))
        )

