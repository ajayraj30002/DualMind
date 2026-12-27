import base64
import csv
import html
from html.parser import HTMLParser
import io
import json
import math
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

import httpx
import numpy as np

try:
    import pymupdf as fitz
except ImportError:
    fitz = None

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

try:
    from supabase import create_client
except ImportError:
    create_client = None

from .config import Config

_embedding_model = None
_embedding_lock = threading.Lock()
_ocr_engine = None
_ocr_lock = threading.Lock()
_DOC_TEXT_CACHE: Dict[tuple, tuple] = {}
_DOC_TEXT_LOCK = threading.Lock()
_DOC_TEXT_CACHE_TTL = 3600.0
_DOC_TEXT_CACHE_MAX = 64


def cache_document_text(user_id: str, filename: str, text: str) -> None:
    if not user_id or not filename or not text:
        return
    now = time.time()
    key = (str(user_id), str(filename))
    with _DOC_TEXT_LOCK:
        if len(_DOC_TEXT_CACHE) >= _DOC_TEXT_CACHE_MAX and key not in _DOC_TEXT_CACHE:
            oldest_key = min(_DOC_TEXT_CACHE.items(), key=lambda item: item[1][0])[0]
            _DOC_TEXT_CACHE.pop(oldest_key, None)
        _DOC_TEXT_CACHE[key] = (now, text)


def get_cached_document_text(user_id: str, filename: str) -> Optional[str]:
    if not user_id or not filename:
        return None
    key = (str(user_id), str(filename))
    now = time.time()
    with _DOC_TEXT_LOCK:
        entry = _DOC_TEXT_CACHE.get(key)
        if not entry:
            return None
        ts, text = entry
        if (now - ts) > _DOC_TEXT_CACHE_TTL:
            _DOC_TEXT_CACHE.pop(key, None)
            return None
        return text


def invalidate_cached_document_text(user_id: str, filename: Optional[str] = None) -> None:
    if not user_id:
        return
    uid = str(user_id)
    with _DOC_TEXT_LOCK:
        if filename:
            _DOC_TEXT_CACHE.pop((uid, str(filename)), None)
        else:
            for k in [k for k in _DOC_TEXT_CACHE if k[0] == uid]:
                _DOC_TEXT_CACHE.pop(k, None)


def _get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        with _embedding_lock:
            if _embedding_model is None:
                if SentenceTransformer is None:
                    raise RuntimeError("sentence-transformers is not installed")
                print("Loading embedding model (paraphrase-MiniLM-L3-v2)...", flush=True)
                _embedding_model = SentenceTransformer("paraphrase-MiniLM-L3-v2")
                print("Small model loaded successfully", flush=True)
    return _embedding_model


def _get_ocr_engine():
    global _ocr_engine
    if _ocr_engine is None:
        with _ocr_lock:
            if _ocr_engine is None:
                from rapidocr_onnxruntime import RapidOCR

                print("Loading local RapidOCR (ONNX Runtime) engine...", flush=True)
                _ocr_engine = RapidOCR()
                print("RapidOCR engine loaded successfully", flush=True)
    return _ocr_engine


supabase = (
    create_client(Config.SUPABASE_URL, Config.SUPABASE_ANON_KEY)
    if (create_client and Config.SUPABASE_URL and Config.SUPABASE_ANON_KEY)
    else None
)

KEYWORD_CANDIDATE_LIMIT = int(os.getenv("KEYWORD_CANDIDATE_LIMIT", "100"))
KEYWORD_TOP_K_MULTIPLIER = int(os.getenv("KEYWORD_TOP_K_MULTIPLIER", "2"))
TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


_DOC_EMBED_MODEL_NAME = "paraphrase-MiniLM-L3-v2"
_DOC_EMBED_DIM = 384


def get_embedding(text: str) -> Optional[list]:
    """Generate embedding using the local sentence-transformers model with SHA-256 caching."""
    try:
        cleaned = (text or "").replace("\n", " ").strip()
        if not cleaned:
            return None
        from .cache import get_cache_manager

        return get_cache_manager().embedding_cache.get_or_compute(
            cleaned,
            model_name=_DOC_EMBED_MODEL_NAME,
            dim=_DOC_EMBED_DIM,
            compute_fn=lambda t: _get_embedding_model().encode(t).tolist(),
        )
    except Exception as e:
        print(f"Embedding error: {e}", flush=True)
        return None


_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do",
    "does", "for", "from", "had", "has", "have", "he", "her", "here", "hers",
    "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just",
    "me", "more", "my", "no", "nor", "not", "of", "on", "or", "our", "out",
    "she", "so", "some", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "to", "too", "up", "us",
    "was", "we", "were", "what", "when", "where", "which", "who", "whom",
    "why", "will", "with", "would", "you", "your",
})

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n(?=[-*?#\d])")


def _tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    tokens = TOKEN_RE.findall((text or "").lower())
    if not remove_stopwords:
        return tokens
    return [tok for tok in tokens if tok not in _STOPWORDS]


def chunk_text_smart(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    """Split text along paragraph and sentence boundaries with word-safe overlap."""
    normalized = (text or "").replace("\r\n", "\n").strip()
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    units: List[str] = []
    for para in re.split(r"\n\s*\n+", normalized):
        para = para.strip()
        if not para:
            continue
        if len(para) <= chunk_size:
            units.append(para)
            continue
        for sent in _SENTENCE_SPLIT_RE.split(para):
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) <= chunk_size:
                units.append(sent)
                continue
            words = sent.split()
            cur = ""
            for word in words:
                candidate = f"{cur} {word}".strip() if cur else word
                if len(candidate) <= chunk_size:
                    cur = candidate
                else:
                    if cur:
                        units.append(cur)
                    cur = word
            if cur:
                units.append(cur)

    chunks: List[str] = []
    current_units: List[str] = []
    current_len = 0

    for unit in units:
        sep = "\n\n" if ("\n" in unit or (current_units and "\n" in current_units[-1])) else " "
        added_len = len(unit) + (len(sep) if current_units else 0)
        if current_units and current_len + added_len > chunk_size:
            chunk_str = (
                "\n\n".join(current_units).strip()
                if any("\n" in u for u in current_units)
                else " ".join(current_units).strip()
            )
            if chunk_str:
                chunks.append(chunk_str)

            overlap_units: List[str] = []
            overlap_len = 0
            for prev in reversed(current_units):
                if overlap_len + len(prev) + (1 if overlap_units else 0) <= overlap:
                    overlap_units.insert(0, prev)
                    overlap_len += len(prev) + (1 if len(overlap_units) > 1 else 0)
                else:
                    break
            if overlap_units and sum(len(u) for u in overlap_units) + len(unit) + len(overlap_units) + 2 > chunk_size:
                overlap_units = []
            if not overlap_units and overlap > 0 and current_units:
                # Word-safe character-tail fallback when the trailing unit exceeds `overlap`
                tail_src = current_units[-1].strip()
                if len(tail_src) > overlap:
                    tail_slice = tail_src[-overlap:]
                    if tail_src[-overlap - 1] not in (" ", "\n", "\t"):
                        first_space = tail_slice.find(" ")
                        if 0 < first_space < len(tail_slice) - 10:
                            tail_slice = tail_slice[first_space + 1:]
                    tail_slice = tail_slice.strip()
                else:
                    tail_slice = tail_src
                if tail_slice and len(tail_slice) + len(unit) + 2 <= chunk_size:
                    overlap_units = [tail_slice]
            current_units = overlap_units
            current_len = sum(len(u) for u in current_units) + max(0, len(current_units) - 1) * 2

        current_units.append(unit)
        current_len += len(unit) + (2 if len(current_units) > 1 else 0)

    if current_units:
        chunk_str = (
            "\n\n".join(current_units).strip()
            if any("\n" in u for u in current_units)
            else " ".join(current_units).strip()
        )
        if chunk_str:
            chunks.append(chunk_str)

    return chunks


def _dedupe_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    unique = []
    for result in results:
        key = (
            result.get("filename", ""),
            result.get("chunk_index", ""),
            result.get("content", "")[:160],
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(result)
    return unique


SUPPORTED_DOCUMENT_EXTENSIONS = frozenset({
    ".pdf", ".xps", ".epub", ".mobi", ".fb2", ".cbz",
    ".docx", ".pptx", ".xlsx", ".odt", ".ods", ".odp",
    ".csv", ".tsv", ".txt", ".md", ".markdown", ".rtf",
    ".json", ".jsonl", ".yaml", ".yml", ".xml", ".html", ".htm", ".xhtml", ".svg",
    ".log", ".eml", ".ini", ".cfg", ".conf",
    ".py", ".js", ".ts", ".jsx", ".tsx", ".sql", ".sh", ".java", ".c", ".cpp", ".go", ".rs",
    ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff",
})

_PYMUPDF_DOC_EXTS = frozenset({".pdf", ".xps", ".epub", ".mobi", ".fb2", ".cbz"})
_IMAGE_OCR_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})
_ZIP_XML_EXTS = frozenset({".docx", ".pptx", ".xlsx", ".odt", ".ods", ".odp"})
_MAX_ZIP_XML_BYTES = 15 * 1024 * 1024


class _VisibleHtmlParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: List[str] = []

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag.lower() in ("script", "style", "noscript"):
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "noscript") and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag.lower() in ("p", "div", "li", "tr", "br", "h1", "h2", "h3", "h4", "h5", "h6"):
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data and data.strip():
            self._chunks.append(data.strip() + " ")

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        return re.sub(r"\n{3,}", "\n\n", raw).strip()


def _read_text_file_safe(file_path: str) -> str:
    with open(file_path, "rb") as f:
        raw = f.read(16 * 1024 * 1024)
    if b"\x00" in raw[:4096]:
        return ""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace")


def _xml_local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _extract_docx_text(zf: zipfile.ZipFile) -> str:
    names = [n for n in zf.namelist() if n.startswith("word/") and n.endswith(".xml") and ("document" in n or "header" in n or "footer" in n)]
    parts: List[str] = []
    total_read = 0
    for name in sorted(names):
        info = zf.getinfo(name)
        if info.file_size > _MAX_ZIP_XML_BYTES or total_read + info.file_size > _MAX_ZIP_XML_BYTES:
            continue
        total_read += info.file_size
        root = ET.fromstring(zf.read(name))
        for p in root.iter():
            if _xml_local(p.tag) == "p":
                txt = "".join(t.text or "" for t in p.iter() if _xml_local(t.tag) == "t").strip()
                if txt:
                    parts.append(txt)
    return "\n".join(parts).strip()


def _extract_pptx_text(zf: zipfile.ZipFile) -> str:
    slide_re = re.compile(r"^ppt/(?:slides/slide|notesSlides/notesSlide)(\d+)\.xml$")
    numbered: List[tuple[int, int, str]] = []
    for name in zf.namelist():
        m = slide_re.match(name)
        if m:
            kind_order = 0 if "/slides/" in name else 1
            numbered.append((int(m.group(1)), kind_order, name))
    numbered.sort()
    parts: List[str] = []
    total_read = 0
    for slide_num, kind_order, name in numbered:
        info = zf.getinfo(name)
        if info.file_size > _MAX_ZIP_XML_BYTES or total_read + info.file_size > _MAX_ZIP_XML_BYTES:
            continue
        total_read += info.file_size
        root = ET.fromstring(zf.read(name))
        texts = [t.text.strip() for t in root.iter() if _xml_local(t.tag) == "t" and t.text and t.text.strip()]
        if texts:
            label = f"Slide {slide_num}" if kind_order == 0 else f"Slide {slide_num} Notes"
            parts.append(f"[{label}]\n" + "\n".join(texts))
    return "\n\n".join(parts).strip()


def _extract_xlsx_text(zf: zipfile.ZipFile) -> str:
    shared_strings: List[str] = []
    total_read = 0
    if "xl/sharedStrings.xml" in zf.namelist():
        info = zf.getinfo("xl/sharedStrings.xml")
        if info.file_size <= _MAX_ZIP_XML_BYTES:
            total_read += info.file_size
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.iter():
                if _xml_local(si.tag) == "si":
                    shared_strings.append("".join(t.text or "" for t in si.iter() if _xml_local(t.tag) == "t"))

    sheets = sorted(n for n in zf.namelist() if re.match(r"^xl/worksheets/sheet\d+\.xml$", n))
    out: List[str] = []
    for idx, sname in enumerate(sheets, 1):
        info = zf.getinfo(sname)
        if info.file_size > _MAX_ZIP_XML_BYTES or total_read + info.file_size > _MAX_ZIP_XML_BYTES:
            continue
        total_read += info.file_size
        root = ET.fromstring(zf.read(sname))
        rows_txt: List[str] = []
        for row in root.iter():
            if _xml_local(row.tag) == "row":
                cells: List[str] = []
                for c in row:
                    if _xml_local(c.tag) != "c":
                        continue
                    ctype = c.attrib.get("t", "")
                    val_txt = ""
                    if ctype == "inlineStr":
                        val_txt = "".join(t.text or "" for t in c.iter() if _xml_local(t.tag) == "t")
                    else:
                        v_node = next((ch for ch in c if _xml_local(ch.tag) == "v"), None)
                        if v_node is not None and v_node.text is not None:
                            if ctype == "s":
                                try:
                                    val_txt = shared_strings[int(v_node.text)]
                                except Exception:
                                    val_txt = v_node.text
                            else:
                                val_txt = v_node.text
                    if val_txt.strip():
                        cells.append(val_txt.strip())
                if cells:
                    rows_txt.append(" | ".join(cells))
        if rows_txt:
            out.append(f"[Sheet {idx}]\n" + "\n".join(rows_txt))
    return "\n\n".join(out).strip()


def _extract_odf_text(zf: zipfile.ZipFile) -> str:
    if "content.xml" not in zf.namelist():
        return ""
    info = zf.getinfo("content.xml")
    if info.file_size > _MAX_ZIP_XML_BYTES:
        return ""
    root = ET.fromstring(zf.read("content.xml"))
    parts: List[str] = []
    for elem in root.iter():
        if _xml_local(elem.tag) in ("p", "h"):
            txt = "".join(elem.itertext()).strip()
            if txt:
                parts.append(txt)
    return "\n".join(parts).strip()


_RTF_SKIP_DESTINATIONS = frozenset({
    "fonttbl", "colortbl", "stylesheet", "info", "pict", "object", "fldinst",
    "datafield", "themedata", "colorschememapping", "latentstyles", "datastore",
    "xmlnstbl", "listtable", "listoverridetable", "revtbl",
})


def _extract_rtf_text(raw_text: str) -> str:
    out: List[str] = []
    stack: List[tuple[int, bool]] = []
    uc = 1
    skipping = False
    skip_chars = 0
    i = 0
    n = len(raw_text)

    while i < n:
        ch = raw_text[i]
        if ch == "\\":
            i += 1
            if i >= n:
                break
            nxt = raw_text[i]
            if nxt in ("\\", "{", "}"):
                if not skipping:
                    if skip_chars > 0:
                        skip_chars -= 1
                    else:
                        out.append(nxt)
                i += 1
            elif nxt == "*":
                skipping = True
                i += 1
            elif nxt == "~":
                if not skipping:
                    out.append(" ")
                i += 1
            elif nxt == "-":
                if not skipping:
                    out.append("-")
                i += 1
            elif nxt == "_":
                i += 1
            elif nxt == "'":
                if i + 2 < n:
                    try:
                        b = bytes([int(raw_text[i + 1:i + 3], 16)])
                        if not skipping:
                            if skip_chars > 0:
                                skip_chars -= 1
                            else:
                                out.append(b.decode("cp1252", errors="replace"))
                        i += 3
                        continue
                    except ValueError:
                        pass
                i += 1
            elif nxt.isalpha():
                w_start = i
                while i < n and raw_text[i].isalpha():
                    i += 1
                word = raw_text[w_start:i]
                p_start = i
                if i < n and raw_text[i] == "-":
                    i += 1
                while i < n and raw_text[i].isdigit():
                    i += 1
                param_str = raw_text[p_start:i] if i > p_start and raw_text[p_start:i] != "-" else ""
                if i < n and raw_text[i] == " ":
                    i += 1
                if word == "uc" and param_str:
                    uc = max(0, int(param_str))
                elif word == "u" and param_str:
                    code = int(param_str)
                    if code < 0:
                        code += 65536
                    if not skipping:
                        out.append(chr(code))
                    skip_chars = uc
                elif word in _RTF_SKIP_DESTINATIONS:
                    skipping = True
                elif not skipping:
                    if word in ("par", "line", "row"):
                        out.append("\n")
                    elif word in ("tab", "cell"):
                        out.append("\t")
            else:
                i += 1
        elif ch == "{":
            stack.append((uc, skipping))
            i += 1
        elif ch == "}":
            if stack:
                uc, skipping = stack.pop()
            i += 1
        elif ch in ("\r", "\n"):
            i += 1
        else:
            if not skipping:
                if skip_chars > 0:
                    skip_chars -= 1
                else:
                    out.append(ch)
            i += 1

    text = "".join(out)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_image_text(file_path: str, ext: str) -> Dict[str, Any]:
    text = ""
    engine_used = "rapidocr_image"
    if getattr(Config, "LOCAL_OCR_ENABLED", True):
        try:
            from PIL import Image
            with Image.open(file_path) as im:
                rgb = im.convert("RGB")
                img_arr = np.asarray(rgb, dtype=np.uint8)
            ocr_res, _ = _get_ocr_engine()(img_arr)
            if ocr_res:
                lines = [str(item[1]).strip() for item in ocr_res if isinstance(item, (list, tuple)) and len(item) >= 2 and item[1]]
                text = "\n".join(ln for ln in lines if ln).strip()
        except Exception as img_err:
            print(f"Image RapidOCR error ({ext}): {img_err}", flush=True)

    if len(text) < 20 and getattr(Config, "ENABLE_GEMINI_PDF_FALLBACK", False):
        mime_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".bmp": "image/bmp",
            ".tif": "image/tiff",
            ".tiff": "image/tiff",
        }
        fb = _extract_file_text_with_gemini(file_path, mime_type=mime_map.get(ext, "image/png"))
        if len(fb) > len(text):
            text = fb
            engine_used = "gemini_vision_fallback"
    return {"text": text, "page_count": 1, "ocr_pages": 1, "engine": engine_used}


def _extract_bytes_with_gemini(
    raw_bytes: bytes,
    mime_type: str = "application/pdf",
    prompt_text: Optional[str] = None,
    timeout_seconds: float = 20.0,
) -> str:
    """Extract text from raw PDF/image bytes via Gemini multimodal inline_data."""
    api_key = Config.get_gemini_ocr_key()
    if not api_key:
        return ""
    if not raw_bytes or len(raw_bytes) > 15 * 1024 * 1024:
        return ""
    try:
        file_b64 = base64.b64encode(raw_bytes).decode("ascii")

        from .services.model_service import model_service
        raw_candidates = model_service.get_fallback_cascade(tier="fast_workhorse", max_candidates=6)
        for fb in ("gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-3.5-flash"):
            if fb not in raw_candidates:
                raw_candidates.append(fb)
        # Gemma and audio/embedding variants do not support application/pdf inline_data
        candidates = [
            m for m in raw_candidates
            if "gemini" in (m or "").lower()
            and not any(bad in (m or "").lower() for bad in ("gemma", "transcribe", "tts", "audio", "whisper", "embed"))
        ][:3]

        instruction = prompt_text or (
            "Extract and transcribe all readable text, headings, code blocks, slide snippets, outputs, "
            "charts, diagrams (describe concisely in text), and tables verbatim. Preserve reading order and return only the extracted text."
        )

        for model_id in candidates:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
            body = {
                "contents": [{
                    "role": "user",
                    "parts": [
                        {"inline_data": {"mime_type": mime_type, "data": file_b64}},
                        {"text": instruction},
                    ],
                }],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 8192},
            }
            resp = httpx.post(
                url,
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                json=body,
                timeout=timeout_seconds,
            )
            if resp.status_code == 200:
                cands = resp.json().get("candidates") or []
                if cands:
                    parts = (cands[0].get("content") or {}).get("parts") or []
                    out = "\n".join(p.get("text", "") for p in parts if not p.get("thought") and p.get("text")).strip()
                    if out:
                        model_service.mark_model_healthy(model_id)
                        return out
            elif resp.status_code == 429:
                try:
                    err_msg = (resp.json().get("error") or {}).get("message") or ""
                except Exception:
                    err_msg = ""
                if "limit: 0" in err_msg.lower():
                    model_service.mark_model_unavailable(model_id)
                else:
                    model_service.mark_model_cooldown(
                        model_id, model_service.parse_retry_after_seconds(err_msg)
                    )
                continue
            elif resp.status_code in (400, 404):
                continue
            else:
                break
    except Exception as exc:
        from .config import sanitize_error_message
        print(f"Gemini file extraction fallback error: {sanitize_error_message(exc)}", flush=True)
    return ""


def _extract_file_text_with_gemini(file_path: str, mime_type: str = "application/pdf") -> str:
    """Fallback text extractor via Gemini multimodal inline_data for scanned PDFs and images."""
    try:
        file_size = os.path.getsize(file_path)
        if file_size <= 0 or file_size > 15 * 1024 * 1024:
            return ""
        with open(file_path, "rb") as f:
            raw_bytes = f.read()
        return _extract_bytes_with_gemini(raw_bytes, mime_type=mime_type, timeout_seconds=20.0)
    except Exception as exc:
        from .config import sanitize_error_message
        print(f"Gemini file extraction read error: {sanitize_error_message(exc)}", flush=True)
        return ""


def _extract_pdf_text_with_gemini(file_path: str) -> str:
    return _extract_file_text_with_gemini(file_path, mime_type="application/pdf")


def _slice_pdf_pages_bytes(file_path: str, page_indices: List[int]) -> bytes:
    """Slice selected 0-indexed PDF pages into an in-memory PDF byte payload."""
    if fitz is None or not page_indices:
        return b""
    with fitz.open(file_path) as src_doc:
        if getattr(src_doc, "needs_pass", False):
            src_doc.authenticate("")
        with fitz.open() as sub_doc:
            for idx in page_indices:
                if 0 <= idx < len(src_doc):
                    sub_doc.insert_pdf(src_doc, from_page=idx, to_page=idx)
            return sub_doc.tobytes(garbage=3, deflate=True) if len(sub_doc) > 0 else b""


def _extract_pdf_batches_with_gemini(
    file_path: str,
    page_indices: List[int],
    batch_size: Optional[int] = None,
    budget_seconds: float = 65.0,
) -> Dict[int, str]:
    """
    Transcribe specified PDF page indices using batched Gemini multimodal requests.
    Returns a mapping from batch-start page_index -> extracted text block.
    """
    if not page_indices or not Config.get_gemini_ocr_key():
        return {}

    per_batch = max(1, int(batch_size or getattr(Config, "GEMINI_PDF_BATCH_PAGES", 12)))
    started = time.monotonic()
    extracted_batches: Dict[int, str] = {}

    for i in range(0, len(page_indices), per_batch):
        if (time.monotonic() - started) >= budget_seconds:
            print("Gemini PDF batch budget exhausted; returning partial fallback text.", flush=True)
            break
        batch = page_indices[i : i + per_batch]
        try:
            pdf_bytes = _slice_pdf_pages_bytes(file_path, batch)
        except Exception as slice_err:
            print(f"PDF slice error for pages {batch[0] + 1}-{batch[-1] + 1}: {slice_err}", flush=True)
            continue
        if not pdf_bytes:
            continue

        page_range_label = f"pages {batch[0] + 1} to {batch[-1] + 1}"
        prompt = (
            f"Extract and transcribe all readable text, headings, code snippets, outputs, diagrams, "
            f"and tables from these {len(batch)} pages ({page_range_label}) verbatim in order. "
            "If a page contains diagrams or flowcharts, summarize the labeled values cleanly."
        )
        batch_text = _extract_bytes_with_gemini(
            pdf_bytes,
            mime_type="application/pdf",
            prompt_text=prompt,
            timeout_seconds=22.0,
        )
        if batch_text:
            extracted_batches[batch[0]] = batch_text
            print(
                f"  Gemini batch ({page_range_label}): extracted {len(batch_text)} chars",
                flush=True,
            )

    return extracted_batches


def _run_rapidocr_on_image_array(engine: Any, img: np.ndarray) -> str:
    result, _ = engine(img)
    if not result:
        return ""

    def _sort_key(item: Any) -> tuple:
        box = item[0] if isinstance(item, (list, tuple)) and len(item) >= 2 else None
        if box and len(box) >= 1 and len(box[0]) >= 2:
            return (round(float(box[0][1]) / 12.0), float(box[0][0]))
        return (0, 0.0)

    lines: List[str] = []
    for item in sorted(result, key=_sort_key):
        if isinstance(item, (list, tuple)) and len(item) >= 2 and item[1]:
            txt = str(item[1]).strip()
            if txt:
                lines.append(txt)
    return "\n".join(lines).strip()


def _ocr_page_with_rapidocr(page: Any, dpi: Optional[int] = None) -> str:
    """Render a single PDF page in-memory via PyMuPDF and run local RapidOCR (ONNX)."""
    if not getattr(Config, "LOCAL_OCR_ENABLED", True):
        return ""
    try:
        render_dpi = int(dpi or getattr(Config, "LOCAL_OCR_DPI", 140))
        pix = page.get_pixmap(dpi=render_dpi, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        engine = _get_ocr_engine()
        text = _run_rapidocr_on_image_array(engine, img)
        # Auto-invert dark slides/chalkboards when original OCR yield is sparse
        if len(text) < 120 and float(np.mean(img)) < 85.0:
            inv_text = _run_rapidocr_on_image_array(engine, 255 - img)
            if len(inv_text) > len(text):
                text = inv_text
        return text
    except Exception as ocr_err:
        print(f"Local RapidOCR page error: {ocr_err}", flush=True)
        return ""


def extract_pdf_text(file_path: str) -> Dict[str, Any]:
    """
    Hybrid PDF extractor:
      Tier 1: PyMuPDF (`fitz`) reading-order extraction per page + empty-password unlock.
      Tier 2: Selective per-page local RapidOCR (`rapidocr-onnxruntime`, dark-slide aware)
              up to LOCAL_OCR_MAX_PAGES / LOCAL_OCR_TIMEOUT_SECONDS.
      Tier 3: `pypdf` fallback if PyMuPDF is unavailable or fails.
      Tier 4: Smart Gemini PDF fallback (when ENABLE_GEMINI_PDF_FALLBACK is enabled):
              - If RapidOCR extracted well on covered pages and skipped later pages (e.g. 9..N),
                batches ONLY the skipped pages to Gemini.
              - If RapidOCR yielded sparse/poor output (or no local text), batches all needed
                pages to Gemini for full multimodal transcription.
    """
    page_map: Dict[int, str] = {}
    ocr_pages = 0
    ocr_attempted_indices: List[int] = []
    ocr_char_counts: List[int] = []
    ocr_needed_indices: List[int] = []
    skipped_ocr_indices: List[int] = []
    page_count = 0
    engine_used = "pymupdf"

    if fitz is not None:
        try:
            ocr_enabled = bool(getattr(Config, "LOCAL_OCR_ENABLED", True))
            max_ocr_pages = int(getattr(Config, "LOCAL_OCR_MAX_PAGES", 8))
            ocr_budget_s = float(getattr(Config, "LOCAL_OCR_TIMEOUT_SECONDS", 20.0))
            ocr_started = time.monotonic()

            with fitz.open(file_path) as doc:
                if getattr(doc, "needs_pass", False):
                    doc.authenticate("")
                page_count = len(doc)
                for page_num, page in enumerate(doc):
                    native = (page.get_text("text", sort=True) or "").strip()
                    has_images = bool(page.get_images(full=False))
                    needs_ocr = len(native) < 40 or (len(native) < 80 and has_images)
                    page_text = native
                    if needs_ocr:
                        ocr_needed_indices.append(page_num)
                        within_ocr_budget = (
                            ocr_enabled
                            and len(ocr_attempted_indices) < max_ocr_pages
                            and (time.monotonic() - ocr_started) < ocr_budget_s
                        )
                        if within_ocr_budget:
                            ocr_attempted_indices.append(page_num)
                            ocr_text = _ocr_page_with_rapidocr(page)
                            ocr_char_counts.append(len(ocr_text))
                            if len(ocr_text) > len(native):
                                ocr_pages += 1
                                page_text = (
                                    f"{native}\n{ocr_text}".strip()
                                    if (native and native not in ocr_text)
                                    else ocr_text
                                )
                        else:
                            skipped_ocr_indices.append(page_num)
                    if page_text:
                        page_map[page_num] = page_text
                        print(f"  Page {page_num + 1}: {len(page_text)} chars", flush=True)
            if ocr_pages > 0:
                engine_used = "pymupdf+rapidocr"
        except Exception as fitz_err:
            print(f"PyMuPDF read error ({fitz_err}); falling back to pypdf", flush=True)
            page_map = {}

    text = "\n".join(page_map[idx] for idx in sorted(page_map)).strip()

    if len(text) < 40 and PdfReader is not None:
        try:
            reader = PdfReader(file_path)
            if getattr(reader, "is_encrypted", False):
                try:
                    reader.decrypt("")
                except Exception:
                    pass
            page_count = max(page_count, len(reader.pages))
            pypdf_map: Dict[int, str] = {}
            for page_num, page in enumerate(reader.pages):
                pt = (page.extract_text() or "").strip()
                if pt:
                    pypdf_map[page_num] = pt
                    print(f"  pypdf Page {page_num + 1}: {len(pt)} chars", flush=True)
            pypdf_text = "\n".join(pypdf_map[idx] for idx in sorted(pypdf_map)).strip()
            if len(pypdf_text) > len(text):
                page_map = pypdf_map
                text = pypdf_text
                engine_used = "pypdf"
        except Exception as e:
            print(f"PDF read error (pypdf): {e}", flush=True)

    # Evaluate whether Gemini PDF multimodal fallback should supplement skipped pages or replace weak OCR
    avg_ocr_chars = (sum(ocr_char_counts) / len(ocr_char_counts)) if ocr_char_counts else 0.0
    sparse_ocr_count = sum(1 for c in ocr_char_counts if c < 60)
    rapidocr_did_well = (
        bool(ocr_attempted_indices)
        and avg_ocr_chars >= 110.0
        and sparse_ocr_count <= max(1, len(ocr_char_counts) // 3)
    )

    gemini_target_indices: List[int] = []
    gemini_mode = "none"
    if getattr(Config, "ENABLE_GEMINI_PDF_FALLBACK", False):
        if fitz is not None and page_count > 0:
            if ocr_needed_indices:
                if rapidocr_did_well and skipped_ocr_indices:
                    gemini_target_indices = list(skipped_ocr_indices)
                    gemini_mode = "remaining_pages"
                elif not rapidocr_did_well:
                    gemini_target_indices = list(ocr_needed_indices)
                    gemini_mode = "full_needed_pages"
            elif len(text) < 120:
                gemini_target_indices = list(range(page_count))
                gemini_mode = "full_pdf"
        elif len(text) < 120:
            gemini_mode = "whole_file"

    if gemini_mode != "none":
        print(
            f"Triggering Gemini PDF fallback (mode={gemini_mode}, target_pages={len(gemini_target_indices) or page_count}, "
            f"avg_ocr_chars={avg_ocr_chars:.1f}, skipped_ocr={len(skipped_ocr_indices)})",
            flush=True,
        )
        per_batch = max(1, int(getattr(Config, "GEMINI_PDF_BATCH_PAGES", 12)))
        if gemini_mode == "whole_file" or (
            gemini_mode != "remaining_pages"
            and len(gemini_target_indices) == page_count
            and len(gemini_target_indices) <= per_batch
        ):
            fallback_text = _extract_pdf_text_with_gemini(file_path)
            if len(fallback_text.strip()) > len(text):
                text = fallback_text.strip()
                engine_used = "pymupdf+rapidocr+gemini_fallback" if ocr_pages > 0 else "gemini_fallback"
        else:
            batch_map = _extract_pdf_batches_with_gemini(file_path, gemini_target_indices)
            if batch_map:
                if gemini_mode == "remaining_pages":
                    # Preserve good native + RapidOCR pages and merge Gemini batches for skipped pages
                    merged_map = dict(page_map)
                    for idx in skipped_ocr_indices:
                        merged_map.pop(idx, None)
                    for start_idx, b_txt in batch_map.items():
                        merged_map[start_idx] = b_txt
                    merged_text = "\n".join(merged_map[idx] for idx in sorted(merged_map)).strip()
                    if len(merged_text) > len(text):
                        text = merged_text
                        engine_used = "pymupdf+rapidocr+gemini_tail"
                else:
                    # Replace poor local OCR pages with batched Gemini transcriptions while keeping native text pages
                    merged_map = {
                        idx: val for idx, val in page_map.items() if idx not in set(gemini_target_indices)
                    }
                    for start_idx, b_txt in batch_map.items():
                        merged_map[start_idx] = b_txt
                    merged_text = "\n".join(merged_map[idx] for idx in sorted(merged_map)).strip()
                    if len(merged_text) > len(text):
                        text = merged_text
                        engine_used = "pymupdf+rapidocr+gemini_fallback" if ocr_pages > 0 else "gemini_fallback"

    return {
        "text": text,
        "page_count": page_count,
        "ocr_pages": ocr_pages,
        "engine": engine_used,
    }


def extract_document_text(file_path: str, filename: Optional[str] = None) -> Dict[str, Any]:
    """Extract text cleanly across PDF, Office (DOCX/PPTX/XLSX/ODF), CSV/JSON/YAML/HTML/TXT/Code, eBooks, and OCR images."""
    ext = os.path.splitext((filename or file_path or "").lower())[1]
    if ext == ".pdf":
        return extract_pdf_text(file_path)

    if ext in _PYMUPDF_DOC_EXTS and fitz is not None:
        return extract_pdf_text(file_path)

    if ext in _IMAGE_OCR_EXTS:
        return _extract_image_text(file_path, ext)

    if ext in _ZIP_XML_EXTS:
        try:
            with zipfile.ZipFile(file_path, "r") as zf:
                if ext == ".docx":
                    txt = _extract_docx_text(zf)
                elif ext == ".pptx":
                    txt = _extract_pptx_text(zf)
                elif ext == ".xlsx":
                    txt = _extract_xlsx_text(zf)
                else:
                    txt = _extract_odf_text(zf)
            return {"text": txt, "page_count": 1, "ocr_pages": 0, "engine": f"ooxml_zip:{ext.lstrip('.')}"}
        except Exception as zip_err:
            print(f"Archive document extraction error ({ext}): {zip_err}", flush=True)
            return {"text": "", "page_count": 0, "ocr_pages": 0, "engine": f"zip_error:{ext}"}

    raw_text = _read_text_file_safe(file_path)
    if not raw_text.strip():
        return {"text": "", "page_count": 0, "ocr_pages": 0, "engine": "empty"}

    if ext in (".csv", ".tsv"):
        delim = "\t" if ext == ".tsv" else ","
        try:
            reader = csv.reader(io.StringIO(raw_text), delimiter=delim)
            rows = [" | ".join(col.strip() for col in row if col is not None) for row in reader]
            formatted = "\n".join(r for r in rows if r.strip()).strip()
            return {"text": formatted or raw_text.strip(), "page_count": 1, "ocr_pages": 0, "engine": f"csv:{ext.lstrip('.')}"}
        except Exception:
            return {"text": raw_text.strip(), "page_count": 1, "ocr_pages": 0, "engine": "plain_text"}

    if ext in (".html", ".htm", ".xhtml", ".svg"):
        parser = _VisibleHtmlParser()
        try:
            parser.feed(raw_text)
            parser.close()
            cleaned = html.unescape(parser.get_text())
            if cleaned:
                return {"text": cleaned, "page_count": 1, "ocr_pages": 0, "engine": "html_parser"}
        except Exception:
            pass

    if ext == ".xml":
        try:
            root = ET.fromstring(raw_text)
            cleaned = "\n".join(t.strip() for t in root.itertext() if t and t.strip()).strip()
            if cleaned:
                return {"text": cleaned, "page_count": 1, "ocr_pages": 0, "engine": "xml_parser"}
        except Exception:
            pass

    if ext == ".rtf":
        return {"text": _extract_rtf_text(raw_text), "page_count": 1, "ocr_pages": 0, "engine": "rtf_text"}

    if ext in (".json", ".jsonl"):
        try:
            if ext == ".json":
                obj = json.loads(raw_text)
                return {"text": json.dumps(obj, indent=2, ensure_ascii=False), "page_count": 1, "ocr_pages": 0, "engine": "json"}
        except Exception:
            pass

    return {"text": raw_text.strip(), "page_count": 1, "ocr_pages": 0, "engine": f"text:{ext.lstrip('.') or 'txt'}"}


def process_and_store_document(file_path: str, user_id: str, filename: str, run_graph: bool = True) -> int:
    """Process any supported document format, chunk it, batch-embed locally, and store in Supabase."""
    print(f"Processing document: {filename}", flush=True)

    ext = os.path.splitext((filename or file_path or "").lower())[1]
    extraction = extract_pdf_text(file_path) if ext == ".pdf" else extract_document_text(file_path, filename)
    text = extraction["text"]
    print(
        f"Document extraction complete via {extraction['engine']} "
        f"(pages={extraction['page_count']}, ocr_pages={extraction['ocr_pages']}, chars={len(text)})",
        flush=True,
    )

    if not text.strip():
        print("No text extracted from PDF", flush=True)
        return 0

    print(f"Total text: {len(text)} chars", flush=True)

    chunks = chunk_text_smart(text, chunk_size=800, overlap=150)

    print(f"Created {len(chunks)} chunks", flush=True)

    if not chunks:
        return 0

    successful = 0
    batch_size = 50

    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i:i + batch_size]
        print(f"  Processing batch {i // batch_size + 1} (chunks {i + 1} to {min(i + batch_size, len(chunks))}/{len(chunks)})", flush=True)

        processed_texts = [t.replace("\n", " ").strip() for t in batch_chunks]

        try:
            from .cache import get_cache_manager

            embeddings = get_cache_manager().embedding_cache.get_many_or_compute(
                processed_texts,
                model_name=_DOC_EMBED_MODEL_NAME,
                dim=_DOC_EMBED_DIM,
                batch_compute_fn=lambda missing: _get_embedding_model().encode(missing).tolist(),
            )
        except Exception as emb_err:
            print(f"    Embedding model warning (storing text chunks for keyword/full-doc search): {emb_err}", flush=True)
            embeddings = [[0.0] * _DOC_EMBED_DIM for _ in batch_chunks]

        try:
            records = []
            for j, (chunk, emb) in enumerate(zip(batch_chunks, embeddings)):
                vec = emb if emb else [0.0] * _DOC_EMBED_DIM
                records.append(
                    {
                        "user_id": user_id,
                        "filename": filename,
                        "chunk_text": chunk,
                        "chunk_index": i + j,
                        "embedding": [float(val) for val in vec],
                    }
                )

            if records:
                supabase.table("document_chunks").insert(records).execute()
                successful += len(records)
                print(f"    Stored {len(records)} chunks in Supabase", flush=True)
        except Exception as e:
            print(f"    Supabase document_chunks insert error: {e}", flush=True)

    if successful > 0:
        try:
            # Check if document already exists
            existing = supabase.table("user_documents").select("*").eq("user_id", user_id).eq("filename", filename).execute()
            if existing.data:
                supabase.table("user_documents").update({"chunk_count": successful}).eq("user_id", user_id).eq("filename", filename).execute()
            else:
                supabase.table("user_documents").insert(
                    {
                        "user_id": user_id,
                        "filename": filename,
                        "chunk_count": successful,
                    }
                ).execute()
            cache_document_text(user_id, filename, text)
            print(f"Successfully stored {successful}/{len(chunks)} chunks", flush=True)
            if run_graph:
                try:
                    from .rag.neo4j_graph import ingest_document_graph

                    ingest_document_graph(user_id=user_id, filename=filename, chunks=chunks)
                except Exception as neo_err:
                    print(f"Neo4j graph ingestion skipped: {neo_err}", flush=True)
            from .cache import get_cache_manager
            from .cache import get_cache_manager
            get_cache_manager().invalidate_user(user_id)
        except Exception as e:
            print(f"Failed to record document: {e}", flush=True)
    else:
        print("No chunks were successfully stored", flush=True)

    return successful


def process_and_store_pdf(file_path: str, user_id: str, filename: str, run_graph: bool = True) -> int:
    """Backward-compatible wrapper delegating to multi-format `process_and_store_document`."""
    return process_and_store_document(file_path, user_id, filename, run_graph=run_graph)


def _filter_by_filename(results: List[Dict[str, Any]], filename: Optional[str]) -> List[Dict[str, Any]]:
    if not filename:
        return results
    return [result for result in results if result.get("filename") == filename]


def search_semantic_chunks(
    question: str,
    user_id: str,
    top_k: int = 5,
    filename: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Search for similar chunks using Supabase vector similarity.
    
    When filename is specified, fetches extra results from the RPC and filters
    by filename in Python to ensure we get results from the target document.
    """
    print(f"Semantic search for: {question[:50]}...", flush=True)

    question_embedding = get_embedding(question)
    if not question_embedding:
        print("Failed to generate question embedding", flush=True)
        return []

    try:
        # When filtering by filename, fetch many more results since the RPC
        # searches ALL documents globally — we filter to the target file in Python
        fetch_count = min(max(top_k * 15, 75), 250) if filename else top_k

        response = supabase.rpc(
            "match_documents",
            {
                "query_embedding": question_embedding,
                "match_user_id": user_id,
                "match_count": fetch_count,
            },
        ).execute()

        results = []
        if response.data:
            for row in response.data:
                similarity_score = row.get("similarity", 0.5)
                results.append(
                    {
                        "content": row["chunk_text"],
                        "similarity": similarity_score,
                        "score": similarity_score,
                        "filename": row["filename"],
                        "chunk_index": row.get("chunk_index"),
                        "retrieval_type": "semantic",
                        "type": "closed_domain",
                    }
                )
            print(f"Semantic results (before filename filter): {len(results)}", flush=True)
        else:
            print("No semantic results found", flush=True)

        # Filter to target file
        results = _filter_by_filename(results, filename)
        if filename:
            print(f"Semantic results (after filename filter for '{filename}'): {len(results)}", flush=True)
        return results[:top_k]
    except Exception as e:
        print(f"Semantic search error: {e}", flush=True)
        return []


def search_keyword_chunks(
    question: str,
    user_id: str,
    top_k: int = 5,
    filename: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Lightweight BM25-style keyword search over a capped chunk set."""
    query_terms = _tokenize(question)
    unique_query_terms = list(dict.fromkeys(query_terms))
    if not unique_query_terms:
        return []

    try:
        query = (
            supabase.table("document_chunks")
            .select("filename,chunk_text,chunk_index")
            .eq("user_id", user_id)
        )
        if filename:
            query = query.eq("filename", filename)
        response = query.limit(KEYWORD_CANDIDATE_LIMIT).execute()
    except Exception as e:
        print(f"Keyword fetch error: {e}", flush=True)
        return []

    rows = response.data or []
    if not rows:
        return []

    docs = []
    doc_freq = Counter()
    for row in rows:
        tokens = _tokenize(row.get("chunk_text", ""))
        token_counts = Counter(tokens)
        docs.append((row, tokens, token_counts))
        for term in set(tokens):
            doc_freq[term] += 1

    total_docs = len(docs)
    avgdl = sum(len(tokens) for _, tokens, _ in docs) / max(total_docs, 1)
    k1 = 1.2
    b = 0.75
    scores = []

    num_q_terms = max(len(unique_query_terms), 1)
    for row, tokens, token_counts in docs:
        dl = len(tokens) or 1
        score = 0.0
        matched_terms = 0
        for term in unique_query_terms:
            tf = token_counts.get(term, 0)
            if tf == 0:
                continue
            matched_terms += 1
            idf = math.log(1 + (total_docs - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
            denom = tf + k1 * (1 - b + b * dl / max(avgdl, 1))
            score += idf * (tf * (k1 + 1) / denom)
        if score > 0:
            coverage = matched_terms / num_q_terms
            scores.append((score, coverage, row))

    scores.sort(key=lambda item: item[0], reverse=True)
    results = []
    
    # Normalize keyword scores to 0-1 range weighted by query-term coverage
    max_score = max([s for s, _, _ in scores]) if scores else 1
    for score, coverage, row in scores[:top_k]:
        rel = (score / max_score) if max_score > 0 else 0.0
        normalized_score = min(rel * (0.35 + 0.65 * coverage), 1.0)
        results.append(
            {
                "content": row.get("chunk_text", ""),
                "keyword_score": normalized_score,
                "similarity": normalized_score,  # Add unified field
                "score": normalized_score,      # Add unified score field
                "filename": row.get("filename", "Unknown"),
                "chunk_index": row.get("chunk_index"),
                "retrieval_type": "keyword",
                "type": "closed_domain",
            }
        )

    print(f"Keyword results: {len(results)}", flush=True)
    return results


def search_similar_chunks(
    question: str,
    user_id: str,
    top_k: int = 5,
    filename: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Hybrid PDF retrieval: semantic search plus capped keyword matching.
    
    When a specific filename is provided, uses semantic-only search (faster).
    Otherwise runs semantic and keyword searches in parallel.
    """
    print(f"\nHybrid search for: '{question[:50]}'", flush=True)
    
    semantic_results = []
    keyword_results = []
    
    keyword_top_k = max(top_k, top_k * KEYWORD_TOP_K_MULTIPLIER)
    
    # Run both searches concurrently — they are completely independent.
    # Keyword search is especially critical for single-document mode because it 
    # explicitly filters by filename at the database level, bypassing RPC limits.
    with ThreadPoolExecutor(max_workers=2) as executor:
        semantic_future = executor.submit(
            search_semantic_chunks, question, user_id, top_k=top_k, filename=filename
        )
        keyword_future = executor.submit(
            search_keyword_chunks, question, user_id, top_k=keyword_top_k, filename=filename
        )
        
        try:
            semantic_results = semantic_future.result(timeout=8)
        except Exception as e:
            print(f"Semantic search failed: {e}", flush=True)
        
        try:
            keyword_results = keyword_future.result(timeout=8)
        except Exception as e:
            print(f"Keyword search failed: {e}", flush=True)

    # Reciprocal Rank Fusion (RRF)
    k = 60
    rrf_scores = {}
    sem_scores = {}
    kw_scores = {}
    chunk_data = {}

    def get_chunk_key(res):
        return (
            res.get("filename", ""),
            res.get("chunk_index", ""),
            res.get("content", "")[:160],
        )

    for rank, res in enumerate(semantic_results):
        key = get_chunk_key(res)
        if key not in chunk_data:
            chunk_data[key] = res
        sem_val = float(res.get("similarity", res.get("score", 0.0)) or 0.0)
        sem_scores[key] = max(sem_scores.get(key, float("-inf")), sem_val)
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (k + rank + 1)

    for rank, res in enumerate(keyword_results):
        key = get_chunk_key(res)
        if key not in chunk_data:
            chunk_data[key] = res
        kw_val = float(res.get("keyword_score", res.get("score", 0.0)) or 0.0)
        kw_scores[key] = max(kw_scores.get(key, 0.0), kw_val)
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (k + rank + 1)

    combined = []
    for key, score in rrf_scores.items():
        res = chunk_data[key].copy()
        sem_val = sem_scores.get(key)
        kw_val = kw_scores.get(key, 0.0)
        if sem_val is not None:
            cal_sim = sem_val if kw_val <= 0 else min(1.0, max(sem_val, 0.7 * sem_val + 0.35 * kw_val))
        else:
            cal_sim = max(kw_val * 0.85, score)
        res["rrf_score"] = score
        res["semantic_score"] = sem_val
        res["keyword_score"] = kw_val
        res["similarity"] = cal_sim
        res["score"] = score + 0.005 * cal_sim
        combined.append(res)

    # Sort by calibrated RRF score (breaks ties cleanly by semantic+keyword agreement)
    combined.sort(key=lambda x: (x.get("score", 0), x.get("similarity", 0)), reverse=True)
    
    print(f"Combined PDF results: {len(combined[:top_k])}", flush=True)
    return combined[:top_k]


def _coerce_chunk_index(val: Any) -> Optional[int]:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, str) and val.isdigit():
        return int(val)
    return None


def _merge_chunk_pair(left: str, right: str) -> str:
    """Merge two consecutive chunks while removing shared overlap at the boundary."""
    l = (left or "").rstrip()
    r = (right or "").lstrip()
    if not l:
        return r
    if not r:
        return l
    max_ov = min(len(l), len(r), 350)
    for k in range(max_ov, 15, -1):
        if l.endswith(r[:k]):
            return l + r[k:]
    return f"{l}\n{r}"


def expand_chunk_neighbors(
    results: List[Dict[str, Any]],
    user_id: str,
    max_expand_chunks: int = 3,
    window: int = 1,
    max_chars_per_chunk: int = 2400,
) -> List[Dict[str, Any]]:
    """
    Fetch and stitch adjacent chunks (chunk_index ± window) for top PDF hits so
    sentences/lists split across chunk boundaries are restored intact.
    """
    if not results or window <= 0 or max_expand_chunks <= 0:
        return results

    chunk_map: Dict[tuple, str] = {}
    for res in results:
        fn = (res.get("filename") or "").strip()
        ci = _coerce_chunk_index(res.get("chunk_index"))
        txt = (res.get("content") or res.get("chunk_text") or "").strip()
        if fn and ci is not None and txt and not res.get("expanded_neighbors"):
            chunk_map.setdefault((fn, ci), txt)

    needed_by_file: Dict[str, set] = {}
    target_positions: List[tuple] = []
    for idx, res in enumerate(results[:max_expand_chunks]):
        if res.get("expanded_neighbors"):
            continue
        fn = (res.get("filename") or "").strip()
        ci = _coerce_chunk_index(res.get("chunk_index"))
        if not fn or ci is None:
            continue
        target_positions.append((idx, fn, ci))
        for offset in range(-window, window + 1):
            nci = ci + offset
            if nci >= 0 and (fn, nci) not in chunk_map:
                needed_by_file.setdefault(fn, set()).add(nci)

    if not target_positions:
        return results

    if needed_by_file and supabase is not None and user_id:
        for fn, idx_set in needed_by_file.items():
            try:
                q = (
                    supabase.table("document_chunks")
                    .select("filename,chunk_text,chunk_index")
                    .eq("user_id", user_id)
                    .eq("filename", fn)
                )
                if hasattr(q, "in_"):
                    resp = q.in_("chunk_index", sorted(idx_set)).execute()
                else:
                    resp = q.execute()
                for row in (resp.data or []):
                    rci = _coerce_chunk_index(row.get("chunk_index"))
                    rtxt = (row.get("chunk_text") or "").strip()
                    if rci is not None and rci in idx_set and rtxt:
                        chunk_map[(fn, rci)] = rtxt
            except Exception as exp_err:
                print(f"Neighbor chunk expansion skipped ({fn}): {exp_err}", flush=True)

    expanded = [dict(r) for r in results]
    for idx, fn, ci in target_positions:
        cur_txt = chunk_map.get((fn, ci)) or (expanded[idx].get("content") or expanded[idx].get("chunk_text") or "").strip()
        if not cur_txt:
            continue

        # Merge forward neighbors first (ci + 1..ci + window) so trailing unfinished sentences stay intact
        merged = cur_txt
        for offset in range(1, window + 1):
            nxt = chunk_map.get((fn, ci + offset))
            if nxt:
                candidate = _merge_chunk_pair(merged, nxt)
                if len(candidate) <= max_chars_per_chunk:
                    merged = candidate
                else:
                    break

        # Merge backward neighbors (ci - 1..ci - window) within remaining character budget
        for offset in range(1, window + 1):
            prv = chunk_map.get((fn, ci - offset))
            if prv:
                candidate = _merge_chunk_pair(prv, merged)
                if len(candidate) <= max_chars_per_chunk:
                    merged = candidate
                else:
                    break

        if merged != cur_txt:
            expanded[idx]["content"] = merged
            expanded[idx]["expanded_neighbors"] = True

    return expanded


def fetch_document_chunks_preview(
    user_id: str,
    filename: str,
    limit: int = 10,
) -> List[Dict[str, Any]]:
    """Fetch leading ordered chunks for an explicitly attached file when lexical/vector search yields 0 hits."""
    if not supabase or not user_id or not filename:
        return []
    try:
        res = (
            supabase.table("document_chunks")
            .select("chunk_text,chunk_index,filename")
            .eq("user_id", user_id)
            .eq("filename", filename)
            .order("chunk_index")
            .limit(max(1, int(limit)))
            .execute()
        )
        out: List[Dict[str, Any]] = []
        for row in res.data or []:
            txt = (row.get("chunk_text") or "").strip()
            if txt:
                out.append({
                    "content": txt,
                    "similarity": 0.72,
                    "score": 0.72,
                    "filename": row.get("filename") or filename,
                    "chunk_index": row.get("chunk_index"),
                    "retrieval_type": "direct_preview",
                    "type": "closed_domain",
                })
        return out
    except Exception as exc:
        print(f"fetch_document_chunks_preview warning: {exc}", flush=True)
        return []


def delete_user_documents(user_id: str, filename: str = None):
    """Delete a user's documents."""
    try:
        if filename:
            supabase.table("document_chunks").delete().eq("user_id", user_id).eq("filename", filename).execute()
            supabase.table("user_documents").delete().eq("user_id", user_id).eq("filename", filename).execute()
        else:
            supabase.table("document_chunks").delete().eq("user_id", user_id).execute()
            supabase.table("user_documents").delete().eq("user_id", user_id).execute()
        try:
            from .rag.neo4j_graph import delete_document_graph

            delete_document_graph(user_id=user_id, filename=filename)
        except Exception as neo_err:
            print(f"Neo4j graph delete skipped: {neo_err}", flush=True)
        from .cache import get_cache_manager
        invalidate_cached_document_text(user_id, filename)
        get_cache_manager().invalidate_user(user_id)
        return True
    except Exception as e:
        print(f"Error deleting: {e}")
        return False
