"""
DualMind Library & Artifact Service

Manages persistent user-uploaded files ("Your files") and DualMind-generated
PDF / DOCX report artifacts ("Artifacts") with strict per-user isolation and
path-traversal protection.
"""
from __future__ import annotations

import csv
import html
import io
import json
import mimetypes
import os
import re
import threading
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape as xml_escape

import pymupdf

from ..config import Config

_ARTIFACT_INDEX_LOCK = threading.Lock()

_ARTIFACT_GEN_VERB_RE = re.compile(
    r"\b(?:create|generate|make|build|export|save|prepare|write|draft|compile|produce|convert|turn|format|give)\b",
    re.IGNORECASE,
)
_ARTIFACT_AS_FORMAT_RE = re.compile(
    r"\b(?:in|as|into|to)\s+(?:a\s+|an\s+)?(?P<fmt>pdf|docx|csv|word(?:\s+document)?|spreadsheet)(?:\s+(?:format|file|report|notes?|document|copy|table|sheet))?\b"
    r"|\b(?:\d{1,2}\s*[-]?\s*pages?\s+)?(?P<fmt2>pdf|docx|csv)\s+(?:report|notes?|document|file|brief|summary|study\s+guide|copy|version|table|sheet|export)\b"
    r"|\b(?P<word>word\s+document(?:\s+report)?)\b"
    r"|\b(?:create|generate|make|build|export|save|prepare|write|draft|compile|produce)\s+(?:a\s+|an\s+|me\s+a\s+)?(?:\d{1,2}\s*[-]?\s*pages?\s+)?(?:\w+\s+){0,3}?(?P<fmt3>pdf|docx|csv)\b",
    re.IGNORECASE,
)
_TARGET_PAGES_RE = re.compile(r"\b(\d{1,2})\s*[-]?\s*pages?\b", re.IGNORECASE)


def _safe_user_segment(user_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(user_id or "").strip())
    cleaned = cleaned.strip("._")
    if not cleaned:
        raise ValueError("Invalid user identifier")
    return cleaned


def safe_filename(filename: str, default: str = "document") -> str:
    raw = os.path.basename(str(filename or "").strip())
    cleaned = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", raw).strip(" .")
    return cleaned or default


def _slug_stem(title: str, default: str = "dualmind_report") -> str:
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(title or "").strip()).strip("_").lower()
    if not stem:
        stem = default
    return stem[:64]


def _user_base_dir(user_id: str) -> Path:
    base = Path(Config.UPLOAD_DIR).resolve() / _safe_user_segment(user_id)
    base.mkdir(parents=True, exist_ok=True)
    return base


def get_user_files_dir(user_id: str) -> Path:
    folder = _user_base_dir(user_id) / "files"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def get_user_artifacts_dir(user_id: str) -> Path:
    folder = _user_base_dir(user_id) / "artifacts"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _ensure_within(target: Path, parent: Path) -> Path:
    resolved_parent = parent.resolve()
    resolved_target = target.resolve()
    if not resolved_target.is_relative_to(resolved_parent):
        raise ValueError("Unsafe path access blocked")
    return resolved_target


def get_user_file_path(user_id: str, filename: str) -> Path:
    files_dir = get_user_files_dir(user_id)
    safe_name = safe_filename(filename)
    return _ensure_within(files_dir / safe_name, files_dir)


def remove_persisted_user_file(user_id: str, filename: str) -> bool:
    try:
        path = get_user_file_path(user_id, filename)
        if path.is_file():
            path.unlink()
            return True
    except Exception:
        pass
    return False


def erase_user_library_storage(user_id: str) -> None:
    import shutil

    try:
        base = Path(Config.UPLOAD_DIR).resolve() / _safe_user_segment(user_id)
        if base.is_dir():
            shutil.rmtree(base, ignore_errors=True)
    except Exception:
        pass


def detect_requested_page_count(question: str) -> Optional[int]:
    """Extract requested page length (e.g. '4 page note' -> 4, clamped to 1..20)."""
    m = _TARGET_PAGES_RE.search(str(question or ""))
    if not m:
        return None
    try:
        pages = int(m.group(1))
        return max(1, min(pages, 20))
    except (TypeError, ValueError):
        return None


def detect_requested_artifact_format(question: str) -> Optional[str]:
    """Return 'pdf', 'docx', or 'csv' when the user explicitly requests a downloadable artifact."""
    q = str(question or "").strip()
    if not q or not _ARTIFACT_GEN_VERB_RE.search(q):
        return None
    m = _ARTIFACT_AS_FORMAT_RE.search(q)
    if not m:
        return None
    raw_fmt = (m.group("fmt") or m.group("fmt2") or m.group("word") or m.group("fmt3") or "").lower()
    if "word" in raw_fmt:
        return "docx"
    if "spreadsheet" in raw_fmt:
        return "csv"
    return raw_fmt if raw_fmt in ("pdf", "docx", "csv") else None


def detect_requested_artifact_spec(question: str) -> Optional[Dict[str, Any]]:
    """Return structured artifact request spec (format + optional target_pages) when triggered."""
    fmt = detect_requested_artifact_format(question)
    pages = detect_requested_page_count(question)
    if not fmt and pages is None:
        return None
    return {"format": fmt, "target_pages": pages}


def _guess_mime_type(filename: str) -> str:
    ext = os.path.splitext(str(filename).lower())[1]
    explicit = {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".md": "text/markdown; charset=utf-8",
        ".markdown": "text/markdown; charset=utf-8",
        ".csv": "text/csv; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".txt": "text/plain; charset=utf-8",
    }
    if ext in explicit:
        return explicit[ext]
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


def list_user_files_enriched(user_id: str, supabase_client: Any) -> List[Dict[str, Any]]:
    """Return uploaded user_documents enriched with local file availability and size."""
    try:
        res = (
            supabase_client.table("user_documents")
            .select("*")
            .eq("user_id", user_id)
            .execute()
        )
        rows = list(res.data or [])
    except Exception as exc:
        print(f"Error listing user_documents for library: {exc}")
        rows = []

    files: List[Dict[str, Any]] = []
    for row in rows:
        fname = str(row.get("filename") or "").strip()
        if not fname:
            continue
        ext = os.path.splitext(fname)[1].lstrip(".").upper() or "FILE"
        size_bytes: Optional[int] = None
        has_original = False
        try:
            disk_path = get_user_file_path(user_id, fname)
            if disk_path.is_file():
                has_original = True
                size_bytes = disk_path.stat().st_size
        except Exception:
            pass

        uploaded_at = row.get("uploaded_at") or row.get("created_at") or ""
        files.append(
            {
                "id": str(row.get("id") or fname),
                "filename": fname,
                "extension": ext,
                "mime_type": _guess_mime_type(fname),
                "chunk_count": int(row.get("chunk_count") or 0),
                "size_bytes": size_bytes,
                "has_original": has_original,
                "uploaded_at": uploaded_at,
            }
        )

    files.sort(key=lambda item: str(item.get("uploaded_at") or ""), reverse=True)
    return files


def resolve_user_file_download(
    user_id: str, doc_identifier: str, supabase_client: Any
) -> Tuple[Optional[Path], str, str, Optional[bytes]]:
    """Resolve an uploaded file owned by user_id for download (original or extracted fallback)."""
    rows: List[Dict[str, Any]] = []
    try:
        res = (
            supabase_client.table("user_documents")
            .select("*")
            .eq("user_id", user_id)
            .eq("id", doc_identifier)
            .limit(1)
            .execute()
        )
        rows = list(res.data or [])
    except Exception:
        rows = []

    if not rows:
        try:
            res = (
                supabase_client.table("user_documents")
                .select("*")
                .eq("user_id", user_id)
                .eq("filename", doc_identifier)
                .limit(1)
                .execute()
            )
            rows = list(res.data or [])
        except Exception:
            rows = []

    if not rows:
        raise FileNotFoundError("Document not found")

    filename = str(rows[0].get("filename") or doc_identifier)
    safe_name = safe_filename(filename)

    try:
        disk_path = get_user_file_path(user_id, safe_name)
        if disk_path.is_file():
            return disk_path, safe_name, _guess_mime_type(safe_name), None
    except ValueError:
        raise FileNotFoundError("Document not found")

    # Fallback for historical uploads before binary persistence: reconstruct indexed chunks cleanly
    try:
        chunk_res = (
            supabase_client.table("document_chunks")
            .select("content,chunk_index")
            .eq("user_id", user_id)
            .eq("filename", filename)
            .order("chunk_index")
            .execute()
        )
        chunks = [str(c.get("content") or "").strip() for c in (chunk_res.data or []) if c.get("content")]
    except Exception:
        chunks = []

    if not chunks:
        raise FileNotFoundError("Original file is no longer available on disk and has no indexed text")

    stem = os.path.splitext(safe_name)[0] or "document"
    fallback_name = f"{stem}_extracted.txt"
    payload = ("\n\n".join(chunks)).encode("utf-8")
    return None, fallback_name, "text/plain; charset=utf-8", payload


# ---------------------------------------------------------------------------
# Artifact Rendering (PDF via PyMuPDF Story, DOCX via pure OpenXML zipfile)
# ---------------------------------------------------------------------------

def _inline_md_to_html(text: str) -> str:
    escaped = html.escape(text, quote=False)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"__(.+?)__", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", escaped)
    return escaped


def _split_md_table_row(line: str) -> List[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _is_md_table_separator(line: str) -> bool:
    s = line.strip()
    if "|" not in s:
        return False
    cells = _split_md_table_row(s)
    return bool(cells) and all(re.match(r"^:?-{2,}:?$", c) for c in cells)


def _markdown_to_report_html(
    title: str,
    content: str,
    sources: Optional[List[Dict[str, Any]]] = None,
    created_at: Optional[str] = None,
) -> str:
    lines = str(content or "").replace("\r\n", "\n").split("\n")
    parts: List[str] = []
    in_ul = False
    in_ol = False
    in_code = False
    code_lines: List[str] = []

    def _close_lists() -> None:
        nonlocal in_ul, in_ol
        if in_ul:
            parts.append("</ul>")
            in_ul = False
        if in_ol:
            parts.append("</ol>")
            in_ol = False

    idx = 0
    total_lines = len(lines)
    while idx < total_lines:
        raw_line = lines[idx]
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            _close_lists()
            if in_code:
                parts.append(f"<pre><code>{html.escape(chr(10).join(code_lines))}</code></pre>")
                code_lines = []
                in_code = False
            else:
                in_code = True
            idx += 1
            continue

        if in_code:
            code_lines.append(raw_line)
            idx += 1
            continue

        if not stripped:
            _close_lists()
            idx += 1
            continue

        if (
            "|" in stripped
            and idx + 1 < total_lines
            and _is_md_table_separator(lines[idx + 1])
        ):
            _close_lists()
            headers = _split_md_table_row(stripped)
            idx += 2
            body_rows: List[List[str]] = []
            while idx < total_lines:
                row_s = lines[idx].strip()
                if not row_s or "|" not in row_s or _is_md_table_separator(row_s):
                    break
                body_rows.append(_split_md_table_row(row_s))
                idx += 1
            thead = "".join(f"<th>{_inline_md_to_html(h)}</th>" for h in headers)
            tbody = "".join(
                "<tr>" + "".join(f"<td>{_inline_md_to_html(c)}</td>" for c in row) + "</tr>"
                for row in body_rows
            )
            parts.append(f"<table><thead><tr>{thead}</tr></thead><tbody>{tbody}</tbody></table>")
            continue

        if stripped in ("---", "***", "___"):
            _close_lists()
            parts.append("<hr/>")
            idx += 1
            continue

        heading_match = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if heading_match:
            _close_lists()
            level = min(len(heading_match.group(1)) + 1, 4)
            parts.append(f"<h{level}>{_inline_md_to_html(heading_match.group(2))}</h{level}>")
            idx += 1
            continue

        ul_match = re.match(r"^[-*•]\s+(.+)$", stripped)
        if ul_match:
            if in_ol:
                parts.append("</ol>")
                in_ol = False
            if not in_ul:
                parts.append("<ul>")
                in_ul = True
            parts.append(f"<li>{_inline_md_to_html(ul_match.group(1))}</li>")
            idx += 1
            continue

        ol_match = re.match(r"^\d+[.)]\s+(.+)$", stripped)
        if ol_match:
            if in_ul:
                parts.append("</ul>")
                in_ul = False
            if not in_ol:
                parts.append("<ol>")
                in_ol = True
            parts.append(f"<li>{_inline_md_to_html(ol_match.group(1))}</li>")
            idx += 1
            continue

        _close_lists()
        parts.append(f"<p>{_inline_md_to_html(stripped)}</p>")
        idx += 1

    if in_code and code_lines:
        parts.append(f"<pre><code>{html.escape(chr(10).join(code_lines))}</code></pre>")
    _close_lists()

    sources_html = ""
    clean_sources = [s for s in (sources or []) if isinstance(s, dict)]
    if clean_sources:
        items = []
        for idx, src in enumerate(clean_sources[:15], start=1):
            label = html.escape(str(src.get("title") or src.get("filename") or src.get("url") or f"Source {idx}"))
            url = str(src.get("url") or "").strip()
            if url:
                items.append(f"<li><strong>[{idx}] {label}</strong><br/><span class='meta'>{html.escape(url)}</span></li>")
            else:
                items.append(f"<li><strong>[{idx}] {label}</strong></li>")
        sources_html = f"<h2>Sources &amp; References</h2><ul class='sources'>{''.join(items)}</ul>"

    ts_label = html.escape(created_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  body {{ font-family: Helvetica, Arial, sans-serif; color: #1a202c; font-size: 10.5pt; line-height: 1.55; margin: 0; }}
  .eyebrow {{ font-size: 8.5pt; letter-spacing: 0.08em; text-transform: uppercase; color: #6d4aff; font-weight: bold; margin-bottom: 4pt; }}
  h1.doc-title {{ font-size: 18pt; color: #11151d; margin: 0 0 4pt 0; padding-bottom: 8pt; border-bottom: 1.5pt solid #e2e6ee; }}
  .doc-meta {{ font-size: 8.5pt; color: #64748b; margin: 0 0 14pt 0; }}
  h2 {{ font-size: 13pt; color: #11151d; margin: 14pt 0 5pt 0; }}
  h3 {{ font-size: 11.2pt; color: #1e293b; margin: 10pt 0 4pt 0; }}
  h4 {{ font-size: 10.5pt; color: #334155; margin: 8pt 0 3pt 0; }}
  p {{ margin: 0 0 7pt 0; }}
  ul, ol {{ margin: 4pt 0 8pt 16pt; padding: 0; }}
  li {{ margin-bottom: 3.5pt; }}
  code {{ font-family: Courier, monospace; font-size: 9.2pt; background: #f1f5f9; padding: 1pt 3pt; }}
  pre {{ font-family: Courier, monospace; font-size: 8.8pt; background: #f4f6fa; border: 0.75pt solid #cbd5e1; padding: 8pt; margin: 8pt 0; white-space: pre-wrap; }}
  table {{ width: 100%; border-collapse: collapse; margin: 8pt 0 10pt 0; font-size: 9.2pt; }}
  th {{ background: #f4f6fa; color: #11151d; font-weight: bold; text-align: left; border: 0.6pt solid #cbd5e1; padding: 5pt 6pt; }}
  td {{ border: 0.6pt solid #cbd5e1; padding: 5pt 6pt; vertical-align: top; color: #1e293b; }}
  hr {{ border: 0; border-top: 0.75pt solid #e2e8f0; margin: 10pt 0; }}
  .sources .meta {{ font-size: 8.5pt; color: #475569; }}
</style>
</head>
<body>
  <div class="eyebrow">DualMind Artifact Report</div>
  <h1 class="doc-title">{html.escape(title)}</h1>
  <div class="doc-meta">Generated by DualMind &middot; {ts_label}</div>
  {''.join(parts)}
  {sources_html}
</body>
</html>"""


def render_pdf_bytes(
    title: str,
    content: str,
    sources: Optional[List[Dict[str, Any]]] = None,
    created_at: Optional[str] = None,
) -> bytes:
    report_html = _markdown_to_report_html(title, content, sources=sources, created_at=created_at)
    story = pymupdf.Story(html=report_html)
    mediabox = pymupdf.paper_rect("a4")
    margin = 48
    where = mediabox + (margin, margin, -margin, -margin)
    buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(buf)
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev, None)
        writer.end_page()
    writer.close()

    with pymupdf.open(stream=buf.getvalue(), filetype="pdf") as pdf_doc:
        total_pages = len(pdf_doc)
        footer_title = (str(title or "DualMind Report").strip()[:56]) or "DualMind Report"
        for page_num, page in enumerate(pdf_doc, start=1):
            y = page.rect.height - 24
            page.insert_text((margin, y), f"DualMind · {footer_title}", fontsize=8.0, color=(0.45, 0.50, 0.58))
            page.insert_text((page.rect.width - margin - 56, y), f"Page {page_num} of {total_pages}", fontsize=8.0, color=(0.45, 0.50, 0.58))
        return pdf_doc.tobytes(deflate=True)


def _strip_inline_md(text: str) -> str:
    cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", str(text or ""))
    cleaned = re.sub(r"__(.+?)__", r"\1", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    return cleaned


def _docx_paragraph(text: str, style: Optional[str] = None, bold: bool = False, color: Optional[str] = None, size_half_pt: Optional[int] = None) -> str:
    p_pr = f"<w:pStyle w:val=\"{xml_escape(style)}\"/>" if style else ""
    r_pr_parts: List[str] = []
    if bold:
        r_pr_parts.append("<w:b/>")
    if color:
        r_pr_parts.append(f"<w:color w:val=\"{xml_escape(color)}\"/>")
    if size_half_pt:
        r_pr_parts.append(f"<w:sz w:val=\"{int(size_half_pt)}\"/>")
    r_pr = f"<w:rPr>{''.join(r_pr_parts)}</w:rPr>" if r_pr_parts else ""
    return (
        f"<w:p><w:pPr>{p_pr}</w:pPr>"
        f"<w:r>{r_pr}<w:t xml:space=\"preserve\">{xml_escape(text)}</w:t></w:r></w:p>"
    )


def _docx_table(headers: List[str], rows: List[List[str]]) -> str:
    cols = max(1, len(headers))
    col_w = int(9638 / cols)

    def _cell_xml(text: str, is_header: bool = False) -> str:
        shd = '<w:shd w:val="clear" w:color="auto" w:fill="F1F5F9"/>' if is_header else ""
        rpr = '<w:rPr><w:b/><w:sz w:val="20"/></w:rPr>' if is_header else '<w:rPr><w:sz w:val="20"/></w:rPr>'
        return (
            f'<w:tc><w:tcPr><w:tcW w:w="{col_w}" w:type="dxa"/>{shd}</w:tcPr>'
            f'<w:p><w:r>{rpr}<w:t xml:space="preserve">{xml_escape(_strip_inline_md(text))}</w:t></w:r></w:p></w:tc>'
        )

    tr_list: List[str] = ["<w:tr>" + "".join(_cell_xml(h, True) for h in headers) + "</w:tr>"]
    for r in rows:
        padded = (list(r) + [""] * cols)[:cols]
        tr_list.append("<w:tr>" + "".join(_cell_xml(c, False) for c in padded) + "</w:tr>")

    borders = (
        '<w:tblBorders>'
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '</w:tblBorders>'
    )
    return f'<w:tbl><w:tblPr>{borders}</w:tblPr>{"".join(tr_list)}</w:tbl>'


def render_docx_bytes(
    title: str,
    content: str,
    sources: Optional[List[Dict[str, Any]]] = None,
    created_at: Optional[str] = None,
) -> bytes:
    ts_label = created_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    body_paragraphs: List[str] = [
        _docx_paragraph("DUALMIND ARTIFACT REPORT", bold=True, color="6D4AFF", size_half_pt=18),
        _docx_paragraph(title, style="Heading1"),
        _docx_paragraph(f"Generated by DualMind · {ts_label}", color="64748B", size_half_pt=18),
        _docx_paragraph(""),
    ]

    in_code = False
    raw_lines = str(content or "").replace("\r\n", "\n").split("\n")
    idx = 0
    while idx < len(raw_lines):
        raw_line = raw_lines[idx]
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            idx += 1
            continue
        if in_code:
            body_paragraphs.append(_docx_paragraph(raw_line, color="1E293B", size_half_pt=19))
            idx += 1
            continue
        if not stripped:
            idx += 1
            continue
        if "|" in stripped and idx + 1 < len(raw_lines) and _is_md_table_separator(raw_lines[idx + 1]):
            headers = _split_md_table_row(stripped)
            idx += 2
            t_rows: List[List[str]] = []
            while idx < len(raw_lines):
                row_s = raw_lines[idx].strip()
                if not row_s or "|" not in row_s or _is_md_table_separator(row_s):
                    break
                t_rows.append(_split_md_table_row(row_s))
                idx += 1
            body_paragraphs.append(_docx_table(headers, t_rows))
            continue
        if stripped in ("---", "***", "___"):
            body_paragraphs.append(_docx_paragraph("────────────────────────────────────────", color="CBD5E1"))
            idx += 1
            continue
        heading_match = re.match(r"^(#{1,3})\s+(.+)$", stripped)
        if heading_match:
            lvl = min(len(heading_match.group(1)) + 1, 3)
            body_paragraphs.append(_docx_paragraph(_strip_inline_md(heading_match.group(2)), style=f"Heading{lvl}"))
            idx += 1
            continue
        ul_match = re.match(r"^[-*•]\s+(.+)$", stripped)
        if ul_match:
            body_paragraphs.append(_docx_paragraph(f"•  {_strip_inline_md(ul_match.group(1))}"))
            idx += 1
            continue
        body_paragraphs.append(_docx_paragraph(_strip_inline_md(stripped)))
        idx += 1

    clean_sources = [s for s in (sources or []) if isinstance(s, dict)]
    if clean_sources:
        body_paragraphs.append(_docx_paragraph("Sources & References", style="Heading2"))
        for idx, src in enumerate(clean_sources[:15], start=1):
            label = str(src.get("title") or src.get("filename") or src.get("url") or f"Source {idx}")
            url = str(src.get("url") or "").strip()
            line = f"[{idx}] {label}" + (f" — {url}" if url else "")
            body_paragraphs.append(_docx_paragraph(line, size_half_pt=20))

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(body_paragraphs)}"
        '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134"/></w:sectPr>'
        "</w:body></w:document>"
    )

    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal">'
        '<w:name w:val="Normal"/><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="22"/><w:color w:val="1A202C"/></w:rPr>'
        '<w:pPr><w:spacing w:after="120" w:line="276" w:lineRule="auto"/></w:pPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading1">'
        '<w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:rPr><w:b/><w:sz w:val="36"/><w:color w:val="11151D"/></w:rPr>'
        '<w:pPr><w:spacing w:before="120" w:after="120"/></w:pPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading2">'
        '<w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:rPr><w:b/><w:sz w:val="28"/><w:color w:val="11151D"/></w:rPr>'
        '<w:pPr><w:spacing w:before="220" w:after="80"/></w:pPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading3">'
        '<w:name w:val="heading 3"/><w:basedOn w:val="Normal"/><w:rPr><w:b/><w:sz w:val="24"/><w:color w:val="1E293B"/></w:rPr>'
        '<w:pPr><w:spacing w:before="160" w:after="60"/></w:pPr></w:style>'
        "</w:styles>"
    )

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        "</Types>"
    )

    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    )

    word_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        "</Relationships>"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("word/_rels/document.xml.rels", word_rels_xml)
        zf.writestr("word/styles.xml", styles_xml)
        zf.writestr("word/document.xml", document_xml)
    return buf.getvalue()


def _artifact_index_path(user_id: str) -> Path:
    return get_user_artifacts_dir(user_id) / "index.json"


def _read_artifact_index(user_id: str) -> List[Dict[str, Any]]:
    idx_path = _artifact_index_path(user_id)
    if not idx_path.is_file():
        return []
    try:
        data = json.loads(idx_path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _write_artifact_index(user_id: str, items: List[Dict[str, Any]]) -> None:
    idx_path = _artifact_index_path(user_id)
    idx_path.write_text(json.dumps(items, indent=2), encoding="utf-8")


def render_csv_bytes(
    title: str,
    markdown_content: str,
    sources: Optional[List[Dict[str, Any]]] = None,
    created_at: Optional[str] = None,
) -> bytes:
    """Extract markdown tables into CSV, or fall back to structured section rows."""
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)

    lines = str(markdown_content or "").splitlines()
    table_blocks: List[List[List[str]]] = []
    i = 0
    n = len(lines)
    while i < n:
        stripped = lines[i].strip()
        if (
            "|" in stripped
            and i + 1 < n
            and _is_md_table_separator(lines[i + 1])
        ):
            headers = _split_md_table_row(lines[i])
            rows: List[List[str]] = []
            i += 2
            while i < n and "|" in lines[i].strip():
                row_line = lines[i].strip()
                if not _is_md_table_separator(row_line):
                    cells = _split_md_table_row(lines[i])
                    if len(cells) < len(headers):
                        cells.extend([""] * (len(headers) - len(cells)))
                    elif len(cells) > len(headers) and headers:
                        cells = cells[: len(headers)]
                    rows.append(cells)
                i += 1
            if headers:
                table_blocks.append([headers, *rows])
            continue
        i += 1

    if table_blocks:
        for idx, block in enumerate(table_blocks):
            if idx > 0:
                writer.writerow([])
            for row in block:
                writer.writerow([re.sub(r"[*_`]", "", cell).strip() for cell in row])
    else:
        writer.writerow(["Section", "Content"])
        current_section = title or "Summary"
        written = 0
        for raw_line in lines:
            s = raw_line.strip()
            if not s or s.startswith("```"):
                continue
            heading_match = re.match(r"^#{1,6}\s+(.+)$", s)
            if heading_match:
                current_section = heading_match.group(1).strip()
                continue
            cleaned = re.sub(r"^[-*•]\s+", "", s)
            cleaned = re.sub(r"^\d+[.)]\s+", "", cleaned)
            cleaned = re.sub(r"[*_`]", "", cleaned).strip()
            if cleaned:
                writer.writerow([current_section, cleaned])
                written += 1
        if written == 0:
            writer.writerow([current_section, str(markdown_content or "").strip()])

    if sources:
        unique_source_rows: List[Tuple[str, str]] = []
        seen_source_keys = set()
        for s_idx, src in enumerate(sources, start=1):
            if not isinstance(src, dict):
                continue
            label = str(src.get("filename") or src.get("title") or src.get("url") or f"Source {s_idx}").strip()
            ref = str(src.get("url") or src.get("filename") or "").strip()
            dedup_key = (label.lower(), ref.lower())
            if dedup_key not in seen_source_keys:
                seen_source_keys.add(dedup_key)
                unique_source_rows.append((label, ref))
        if unique_source_rows:
            writer.writerow([])
            writer.writerow(["Sources", "Reference"])
            for label, ref in unique_source_rows:
                writer.writerow([label, ref])

    return ("\ufeff" + buf.getvalue()).encode("utf-8")


def create_artifact(
    user_id: str,
    title: str,
    content: str,
    fmt: str = "pdf",
    session_id: Optional[str] = None,
    sources: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    normalized_fmt = str(fmt or "pdf").strip().lower()
    if normalized_fmt not in ("pdf", "docx", "csv"):
        raise ValueError("Unsupported artifact format. Use 'pdf', 'docx', or 'csv'.")

    clean_title = str(title or "").strip()[:140] or "DualMind Report"
    clean_content = str(content or "").strip()
    if not clean_content:
        raise ValueError("Artifact content cannot be empty.")

    now = datetime.now(timezone.utc)
    ts_iso = now.isoformat()
    ts_readable = now.strftime("%Y-%m-%d %H:%M UTC")
    artifact_id = f"art_{uuid.uuid4().hex[:12]}"
    stem = _slug_stem(clean_title)
    stored_filename = f"{stem}_{artifact_id[-6:]}.{normalized_fmt}"

    if normalized_fmt == "pdf":
        payload = render_pdf_bytes(clean_title, clean_content, sources=sources, created_at=ts_readable)
    elif normalized_fmt == "docx":
        payload = render_docx_bytes(clean_title, clean_content, sources=sources, created_at=ts_readable)
    else:
        payload = render_csv_bytes(clean_title, clean_content, sources=sources, created_at=ts_readable)

    artifacts_dir = get_user_artifacts_dir(user_id)
    target_path = _ensure_within(artifacts_dir / stored_filename, artifacts_dir)
    target_path.write_bytes(payload)

    preview_text = re.sub(r"\s+", " ", re.sub(r"[#*_`>-]+", " ", clean_content)).strip()[:160]
    record = {
        "id": artifact_id,
        "title": clean_title,
        "filename": stored_filename,
        "format": normalized_fmt,
        "mime_type": _guess_mime_type(stored_filename),
        "size_bytes": len(payload),
        "created_at": ts_iso,
        "session_id": session_id,
        "source_count": len([s for s in (sources or []) if isinstance(s, dict)]),
        "preview": preview_text,
    }

    with _ARTIFACT_INDEX_LOCK:
        items = _read_artifact_index(user_id)
        items.insert(0, record)
        _write_artifact_index(user_id, items)

    return record


def list_artifacts(user_id: str) -> List[Dict[str, Any]]:
    artifacts_dir = get_user_artifacts_dir(user_id)
    with _ARTIFACT_INDEX_LOCK:
        items = _read_artifact_index(user_id)
        valid: List[Dict[str, Any]] = []
        changed = False
        for item in items:
            fname = str(item.get("filename") or "")
            if not fname:
                changed = True
                continue
            try:
                p = _ensure_within(artifacts_dir / fname, artifacts_dir)
                if p.is_file():
                    valid.append(item)
                else:
                    changed = True
            except ValueError:
                changed = True
        if changed:
            _write_artifact_index(user_id, valid)
        return valid


def resolve_artifact_download(user_id: str, artifact_id: str) -> Tuple[Path, str, str]:
    artifacts_dir = get_user_artifacts_dir(user_id)
    with _ARTIFACT_INDEX_LOCK:
        items = _read_artifact_index(user_id)
    match = next((it for it in items if str(it.get("id")) == str(artifact_id)), None)
    if not match:
        raise FileNotFoundError("Artifact not found")
    path = _ensure_within(artifacts_dir / str(match["filename"]), artifacts_dir)
    if not path.is_file():
        raise FileNotFoundError("Artifact file missing on disk")
    fmt = str(match.get("format") or "pdf").lower()
    download_name = f"{_slug_stem(str(match.get('title') or 'dualmind_report'))}.{fmt}"
    return path, download_name, _guess_mime_type(download_name)


def delete_artifact(user_id: str, artifact_id: str) -> bool:
    artifacts_dir = get_user_artifacts_dir(user_id)
    with _ARTIFACT_INDEX_LOCK:
        items = _read_artifact_index(user_id)
        remaining: List[Dict[str, Any]] = []
        removed = False
        for it in items:
            if str(it.get("id")) == str(artifact_id):
                removed = True
                try:
                    p = _ensure_within(artifacts_dir / str(it.get("filename") or ""), artifacts_dir)
                    if p.is_file():
                        p.unlink()
                except Exception:
                    pass
            else:
                remaining.append(it)
        if removed:
            _write_artifact_index(user_id, remaining)
        return removed
