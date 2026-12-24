import math
import os
import re
from collections import Counter
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional
import base64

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


def _extract_pdf_text_with_gemini(file_path: str) -> str:
    """Fallback PDF text extractor via Gemini multimodal inline_data for scanned/complex PDFs."""
    api_key = Config.get_gemini_key() or Config.GEMINI_API_KEY
    if not api_key:
        return ""
    try:
        file_size = os.path.getsize(file_path)
        if file_size <= 0 or file_size > 15 * 1024 * 1024:
            return ""
        with open(file_path, "rb") as f:
            pdf_b64 = base64.b64encode(f.read()).decode("ascii")

        from .services.model_service import model_service
        candidates = model_service.get_fallback_cascade(tier="fast_workhorse", max_candidates=4)
        for fb in ("gemini-2.5-flash", "gemini-2.5-flash-lite"):
            if fb not in candidates:
                candidates.append(fb)

        for model_id in candidates:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
            body = {
                "contents": [{
                    "role": "user",
                    "parts": [
                        {"inline_data": {"mime_type": "application/pdf", "data": pdf_b64}},
                        {"text": "Extract and transcribe all readable text, headings, code blocks, and tables from this PDF verbatim. Preserve order and return only the extracted text."},
                    ],
                }],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 8192},
            }
            resp = httpx.post(
                url,
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                json=body,
                timeout=25.0,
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
        print(f"Gemini PDF extraction fallback error: {sanitize_error_message(exc)}", flush=True)
    return ""


def _ocr_page_with_rapidocr(page: Any, dpi: Optional[int] = None) -> str:
    """Render a single PDF page in-memory via PyMuPDF and run local RapidOCR (ONNX)."""
    if not getattr(Config, "LOCAL_OCR_ENABLED", True):
        return ""
    try:
        render_dpi = int(dpi or getattr(Config, "LOCAL_OCR_DPI", 175))
        pix = page.get_pixmap(dpi=render_dpi, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        engine = _get_ocr_engine()
        result, _ = engine(img)
        if not result:
            return ""
        # Sort top-to-bottom then left-to-right using bounding box top-left corner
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
    except Exception as ocr_err:
        print(f"Local RapidOCR page error: {ocr_err}", flush=True)
        return ""


def extract_pdf_text(file_path: str) -> Dict[str, Any]:
    """
    Hybrid local PDF extractor:
      Tier 1: PyMuPDF (`fitz`) reading-order extraction per page + empty-password unlock.
      Tier 2: Selective per-page local RapidOCR (`rapidocr-onnxruntime`) for scanned,
              skewed, watermarked, or image-only pages.
      Tier 3: `pypdf` fallback if PyMuPDF is unavailable or fails.
      Tier 4: Optional Gemini PDF API fallback (only if ENABLE_GEMINI_PDF_FALLBACK=true).
    """
    page_texts: List[str] = []
    ocr_pages = 0
    ocr_needed_pages = 0
    skipped_ocr_pages = 0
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
                        ocr_needed_pages += 1
                        within_ocr_budget = (
                            ocr_enabled
                            and ocr_pages < max_ocr_pages
                            and (time.monotonic() - ocr_started) < ocr_budget_s
                        )
                        if within_ocr_budget:
                            ocr_text = _ocr_page_with_rapidocr(page)
                            if len(ocr_text) > len(native):
                                ocr_pages += 1
                                page_text = f"{native}\n{ocr_text}".strip() if (native and native not in ocr_text) else ocr_text
                        else:
                            skipped_ocr_pages += 1
                    if page_text:
                        page_texts.append(page_text)
                        print(f"  Page {page_num + 1}: {len(page_text)} chars", flush=True)
            if ocr_pages > 0:
                engine_used = "pymupdf+rapidocr"
        except Exception as fitz_err:
            print(f"PyMuPDF read error ({fitz_err}); falling back to pypdf", flush=True)
            page_texts = []

    text = "\n".join(page_texts).strip()

    if len(text) < 40 and PdfReader is not None:
        try:
            reader = PdfReader(file_path)
            if getattr(reader, "is_encrypted", False):
                try:
                    reader.decrypt("")
                except Exception:
                    pass
            page_count = max(page_count, len(reader.pages))
            pypdf_parts: List[str] = []
            for page_num, page in enumerate(reader.pages):
                pt = (page.extract_text() or "").strip()
                if pt:
                    pypdf_parts.append(pt)
                    print(f"  pypdf Page {page_num + 1}: {len(pt)} chars", flush=True)
            pypdf_text = "\n".join(pypdf_parts).strip()
            if len(pypdf_text) > len(text):
                text = pypdf_text
                engine_used = "pypdf"
        except Exception as e:
            print(f"PDF read error (pypdf): {e}", flush=True)

    sparse_scanned_pdf = (
        len(text) < 40
        or skipped_ocr_pages > 0
        or (ocr_needed_pages > 0 and len(text) < max(80, page_count * 60))
    )
    if sparse_scanned_pdf and getattr(Config, "ENABLE_GEMINI_PDF_FALLBACK", False):
        print(
            f"Local extraction insufficient (chars={len(text)}, ocr_pages={ocr_pages}, skipped_ocr={skipped_ocr_pages}); "
            "trying Gemini PDF vision fallback...",
            flush=True,
        )
        fallback_text = _extract_pdf_text_with_gemini(file_path)
        if len(fallback_text.strip()) > len(text):
            text = fallback_text.strip()
            engine_used = "pymupdf+rapidocr+gemini_fallback" if ocr_pages > 0 else "gemini_fallback"

    return {
        "text": text,
        "page_count": page_count,
        "ocr_pages": ocr_pages,
        "engine": engine_used,
    }


def process_and_store_pdf(file_path: str, user_id: str, filename: str, run_graph: bool = True) -> int:
    """Process PDF, chunk it, batch-generate embeddings locally, and batch-store in Supabase."""
    print(f"Processing PDF: {filename}", flush=True)

    extraction = extract_pdf_text(file_path)
    text = extraction["text"]
    print(
        f"PDF extraction complete via {extraction['engine']} "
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
