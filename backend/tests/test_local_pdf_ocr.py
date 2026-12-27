"""Verification tests for local PyMuPDF + selective RapidOCR PDF extraction."""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("SUPABASE_URL", "https://example.supabase.co")
os.environ.setdefault("SUPABASE_ANON_KEY", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJyb2xlIjoiYW5vbiJ9.ZHVtbXktc2lnbmF0dXJl")

pymupdf = pytest.importorskip("pymupdf")
pytest.importorskip("rapidocr_onnxruntime")
from PIL import Image, ImageDraw, ImageFont

from app import vector_store


def _make_text_image_bytes(lines: list[str], width: int = 900, height: int = 360) -> bytes:
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 34)
    except Exception:
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 34)
        except Exception:
            font = ImageFont.load_default()
    y = 40
    for ln in lines:
        draw.text((40, y), ln, fill="black", font=font)
        y += 62
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_extract_pdf_text_digital_scanned_mixed_and_encrypted(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(vector_store.Config, "GEMINI_OCR_API_KEY", "ocr-test-key")
    monkeypatch.setattr(
        vector_store,
        "_extract_bytes_with_gemini",
        lambda raw_bytes, mime_type="application/pdf", prompt_text=None, timeout_seconds=25.0: (
            "TAX INVOICE CBIC INDIA CREDIT AND DEBIT NOTES RULES INVOICE TOTAL INR 45000"
        ),
    )

    # 1. Pure digital PDF (uses PyMuPDF directly, 0 OCR pages)
    digital_pdf = tmp_path / "digital.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), "Section 31 of the CGST Act specifies Tax Invoice timelines and rules.", fontsize=14)
        doc.save(str(digital_pdf))

    res_digital = vector_store.extract_pdf_text(str(digital_pdf))
    assert res_digital["engine"] == "pymupdf"
    assert res_digital["ocr_pages"] == 0
    assert "CGST Act" in res_digital["text"]

    # 2. Pure scanned/image-only PDF (no selectable text layer -> routes to GEMINI_OCR_API_KEY)
    scanned_pdf = tmp_path / "scanned.pdf"
    img_bytes = _make_text_image_bytes([
        "TAX INVOICE CBIC INDIA",
        "CREDIT AND DEBIT NOTES RULES",
        "INVOICE TOTAL INR 45000",
    ])
    with pymupdf.open() as doc:
        page = doc.new_page(width=900, height=360)
        page.insert_image(page.rect, stream=img_bytes)
        doc.save(str(scanned_pdf))

    res_scanned = vector_store.extract_pdf_text(str(scanned_pdf))
    assert res_scanned["engine"] == "gemini_ocr"
    assert res_scanned["ocr_pages"] == 1
    upper_scan = res_scanned["text"].upper()
    assert "INVOICE" in upper_scan
    assert "CBIC" in upper_scan or "CREDIT" in upper_scan

    # 3. Mixed PDF: Page 1 digital + Page 2 watermarked scan -> OCR runs ONLY on Page 2 via Gemini OCR
    mixed_pdf = tmp_path / "mixed.pdf"
    with pymupdf.open() as doc:
        p1 = doc.new_page()
        p1.insert_text((72, 72), "Executive Overview: This report covers Q4 regulatory compliance updates across regions.", fontsize=13)
        p2 = doc.new_page(width=900, height=360)
        p2.insert_text((36, 20), "Page 2", fontsize=10)  # small header watermark + full image
        p2.insert_image(pymupdf.Rect(0, 40, 900, 360), stream=img_bytes)
        doc.save(str(mixed_pdf))

    res_mixed = vector_store.extract_pdf_text(str(mixed_pdf))
    assert res_mixed["engine"] == "pymupdf+gemini_ocr"
    assert res_mixed["page_count"] == 2
    assert res_mixed["ocr_pages"] == 1
    assert "regulatory compliance" in res_mixed["text"].lower()
    assert "INVOICE" in res_mixed["text"].upper()

    # 4. Empty-password owner-restricted PDF -> unlocks automatically
    enc_pdf = tmp_path / "restricted.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), "Confidential GST circular circular-no-148 readable after empty-password unlock.", fontsize=13)
        doc.save(
            str(enc_pdf),
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner-secret",
            user_pw="",
            permissions=pymupdf.PDF_PERM_PRINT,
        )

    res_enc = vector_store.extract_pdf_text(str(enc_pdf))
    assert "circular-no-148" in res_enc["text"]


def test_document_text_ram_cache_and_deferred_graph_on_upload(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from tests.test_session_persistence import _FakeSupabase
    from app import main
    from app.auth import get_current_user
    from app.rag import hybrid

    # 1. RAM text cache avoids Supabase round-trip in fetch_full_document
    vector_store.invalidate_cached_document_text("u_cache_1", "fast.pdf")
    vector_store.cache_document_text("u_cache_1", "fast.pdf", "Full extracted document text in RAM.")

    class _NoQuerySupabase:
        def table(self, *_a):
            raise AssertionError("fetch_full_document should hit RAM cache without querying Supabase")

    monkeypatch.setattr(vector_store, "supabase", _NoQuerySupabase())
    monkeypatch.setattr(hybrid, "closed_supabase", _NoQuerySupabase())
    assert hybrid.fetch_full_document("u_cache_1", "fast.pdf") == "Full extracted document text in RAM."

    vector_store.invalidate_cached_document_text("u_cache_1", "fast.pdf")
    assert vector_store.get_cached_document_text("u_cache_1", "fast.pdf") is None

    # 2. /upload passes run_graph=False and schedules _background_ingest_and_enrich_graph asynchronously
    fake_db = _FakeSupabase()
    monkeypatch.setattr(main, "supabase", fake_db)
    monkeypatch.setattr(vector_store, "supabase", fake_db)

    seen_calls = {"run_graph": None, "bg_args": None}

    def fake_process(file_path, user_id, filename, run_graph=True):
        seen_calls["run_graph"] = run_graph
        return 3

    def fake_bg(user_id, filename):
        seen_calls["bg_args"] = (user_id, filename)

    monkeypatch.setattr(main, "process_and_store_pdf", fake_process)
    monkeypatch.setattr(main, "_background_ingest_and_enrich_graph", fake_bg)
    main.app.dependency_overrides[get_current_user] = lambda: {"user_id": "u_up_1", "email": "up@example.com"}
    try:
        client = TestClient(main.app)
        res = client.post(
            "/upload",
            files={"file": ("sample.pdf", b"%PDF-1.4\n%fake\n", "application/pdf")},
        )
        assert res.status_code == 200
        assert res.json()["chunk_count"] == 3
        assert seen_calls["run_graph"] is False
        assert seen_calls["bg_args"] == ("u_up_1", "sample.pdf")
    finally:
        main.app.dependency_overrides.clear()


def test_startup_warmup_preloads_embedding_model(monkeypatch):
    from app import main

    called = {"emb": False}

    def fake_get_emb():
        called["emb"] = True
        return object()

    monkeypatch.setenv("DISABLE_MODEL_WARMUP", "false")
    monkeypatch.setattr(vector_store, "_get_embedding_model", fake_get_emb)
    monkeypatch.setattr(main.Config, "get_gemini_key", classmethod(lambda cls: None))

    threads = []
    orig_thread = main.threading.Thread

    def capture_thread(*a, **kw):
        t = orig_thread(*a, **kw)
        threads.append(t)
        return t

    monkeypatch.setattr(main.threading, "Thread", capture_thread)
    main._warmup_model_catalog()
    for t in threads:
        t.join(timeout=5.0)
    assert called["emb"] is True


def test_extract_pdf_text_routes_slide_deck_to_gemini_ocr_batches(monkeypatch, tmp_path: Path):
    slide_pdf = tmp_path / "slides.pdf"
    img_bytes = _make_text_image_bytes(["SLIDE CODE SAMPLE"], width=600, height=200)
    with pymupdf.open() as doc:
        for idx in range(5):
            page = doc.new_page(width=900, height=400)
            page.insert_text((40, 30), f"Slide {idx + 1} summary notes.", fontsize=12)
            page.insert_image(pymupdf.Rect(0, 60, 600, 260), stream=img_bytes)
        doc.save(str(slide_pdf))

    captured_batches = []

    def fake_gemini_bytes(raw_bytes, mime_type="application/pdf", prompt_text=None, timeout_seconds=25.0):
        with pymupdf.open(stream=raw_bytes, filetype="pdf") as sliced:
            captured_batches.append(len(sliced))
        return f"Gemini Slide OCR Batch {len(captured_batches)}: SLIDE CODE SAMPLE"

    monkeypatch.setattr(vector_store, "_extract_bytes_with_gemini", fake_gemini_bytes)
    monkeypatch.setattr(vector_store.Config, "GEMINI_PDF_BATCH_PAGES", 3)
    monkeypatch.setattr(vector_store.Config, "GEMINI_OCR_API_KEY", "ocr-key-slides")

    res = vector_store.extract_pdf_text(str(slide_pdf))
    assert res["page_count"] == 5
    assert res["ocr_pages"] == 5
    assert captured_batches == [3, 2]
    assert "gemini_ocr" in res["engine"]
    assert "Gemini Slide OCR Batch 1" in res["text"]
    assert "Gemini Slide OCR Batch 2" in res["text"]


def test_extract_pdf_text_raises_gemini_ocr_error_when_ocr_key_missing(monkeypatch, tmp_path: Path):
    import pytest

    slide_pdf = tmp_path / "scanned_slides.pdf"
    img_bytes = _make_text_image_bytes(["Python list del vs remove"], width=600, height=200)
    with pymupdf.open() as doc:
        for idx in range(2):
            page = doc.new_page(width=900, height=400)
            page.insert_text((40, 30), f"Slide {idx + 1}", fontsize=10)
            page.insert_image(pymupdf.Rect(0, 60, 600, 260), stream=img_bytes)
        doc.save(str(slide_pdf))

    monkeypatch.setattr(vector_store.Config, "GEMINI_OCR_API_KEY", None)
    monkeypatch.delenv("GEMINI_OCR_API_KEY", raising=False)
    monkeypatch.setattr(vector_store.Config, "GEMINI_API_KEY", "main-key-ignored")

    with pytest.raises(vector_store.GeminiOCRError) as exc_info:
        vector_store.extract_pdf_text(str(slide_pdf))
    assert exc_info.value.status_code == 503
    assert "GEMINI_OCR_API_KEY" in str(exc_info.value)


def test_multi_format_document_extraction_and_upload_validation(monkeypatch, tmp_path: Path):
    import zipfile
    from fastapi.testclient import TestClient
    from app import main
    from app.auth import get_current_user

    # 1. DOCX OOXML
    docx_p = tmp_path / "notes.docx"
    with zipfile.ZipFile(docx_p, "w") as zf:
        zf.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Board AI Strategy</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>10.9 percentage points ROE advantage.</w:t></w:r></w:p></w:body></w:document>",
        )
    res_docx = vector_store.extract_document_text(str(docx_p))
    assert "Board AI Strategy" in res_docx["text"]
    assert "10.9 percentage points" in res_docx["text"]

    # 2. PPTX slide + notes
    pptx_p = tmp_path / "deck.pptx"
    with zipfile.ZipFile(pptx_p, "w") as zf:
        zf.writestr(
            "ppt/slides/slide1.xml",
            '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            "<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Outcome Pricing</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>",
        )
        zf.writestr(
            "ppt/notesSlides/notesSlide1.xml",
            '<p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            "<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Fini charges $0.69 per ticket.</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:notes>",
        )
    res_pptx = vector_store.extract_document_text(str(pptx_p))
    assert "Outcome Pricing" in res_pptx["text"]
    assert "Fini charges $0.69 per ticket." in res_pptx["text"]

    # 3. XLSX shared strings + sheet
    xlsx_p = tmp_path / "metrics.xlsx"
    with zipfile.ZipFile(xlsx_p, "w") as zf:
        zf.writestr("xl/sharedStrings.xml", '<sst><si><t>Metric</t></si><si><t>Uber Cap</t></si></sst>')
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<worksheet><sheetData><row><c t="s"><v>0</v></c><c t="s"><v>1</v></c><c><v>1500</v></c></row></sheetData></worksheet>',
        )
    res_xlsx = vector_store.extract_document_text(str(xlsx_p))
    assert "Uber Cap" in res_xlsx["text"]
    assert "1500" in res_xlsx["text"]

    # 4. CSV, HTML, RTF
    csv_p = tmp_path / "data.csv"
    csv_p.write_text("company,cap\nUber,1500\n", encoding="utf-8")
    assert "Uber | 1500" in vector_store.extract_document_text(str(csv_p))["text"]

    html_p = tmp_path / "page.html"
    html_p.write_text("<html><script>bad()</script><body><h1>AI Policy</h1><p>Audit rights</p></body></html>", encoding="utf-8")
    html_txt = vector_store.extract_document_text(str(html_p))["text"]
    assert "AI Policy" in html_txt and "Audit rights" in html_txt and "bad()" not in html_txt

    rtf_p = tmp_path / "note.rtf"
    rtf_p.write_text(r"{\rtf1\ansi\b Governance Checklist\par Vendor audit clause}", encoding="utf-8")
    assert "Governance Checklist" in vector_store.extract_document_text(str(rtf_p))["text"]

    # 5. Standalone PNG OCR (via GEMINI_OCR_API_KEY)
    monkeypatch.setattr(vector_store.Config, "GEMINI_OCR_API_KEY", "ocr-key-png")
    monkeypatch.setattr(
        vector_store,
        "_extract_bytes_with_gemini",
        lambda raw_bytes, mime_type="image/png", prompt_text=None, timeout_seconds=25.0: "RBAC AUDIT VERIFIED",
    )
    png_p = tmp_path / "scan.png"
    png_p.write_bytes(_make_text_image_bytes(["RBAC AUDIT VERIFIED"]))
    res_png = vector_store.extract_document_text(str(png_p))
    assert "RBAC" in res_png["text"].upper()

    # 6. /upload accepts multi-format files (.csv/.docx) and rejects executables (.exe)
    monkeypatch.setattr(main, "process_and_store_pdf", lambda path, uid, fname, run_graph=False: 2)
    monkeypatch.setattr(main, "_background_ingest_and_enrich_graph", lambda *a, **kw: None)
    main.app.dependency_overrides[get_current_user] = lambda: {"user_id": "u_multi_ext", "email": "m@example.com"}
    try:
        client = TestClient(main.app)
        ok_csv = client.post("/upload", files={"file": ("metrics.csv", b"a,b\n1,2\n", "text/csv")})
        assert ok_csv.status_code == 200
        assert ok_csv.json()["filename"] == "metrics.csv"

        bad_exe = client.post("/upload", files={"file": ("payload.exe", b"MZ...", "application/octet-stream")})
        assert bad_exe.status_code == 400
    finally:
        main.app.dependency_overrides.clear()
