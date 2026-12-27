from pathlib import Path
import pymupdf

from app.config import Config
from app import vector_store


def _make_blank_pdf(path: Path, num_pages: int) -> None:
    doc = pymupdf.open()
    for _ in range(num_pages):
        doc.new_page(width=400, height=300)
    doc.save(str(path))
    doc.close()


def test_rapidocr_good_sends_only_skipped_pages_to_gemini(tmp_path, monkeypatch):
    pdf_path = tmp_path / "scanned_12p.pdf"
    _make_blank_pdf(pdf_path, 12)

    monkeypatch.setattr(Config, "LOCAL_OCR_ENABLED", True)
    monkeypatch.setattr(Config, "LOCAL_OCR_MAX_PAGES", 8)
    monkeypatch.setattr(Config, "ENABLE_GEMINI_PDF_FALLBACK", True)
    monkeypatch.setattr(Config, "GEMINI_PDF_BATCH_PAGES", 12)
    monkeypatch.setattr(Config, "GEMINI_OCR_API_KEY", "ocr-key-123")

    ocr_calls = []

    def fake_rapidocr(_page, dpi=None):
        ocr_calls.append(1)
        idx = len(ocr_calls)
        return f"Local OCR content on page {idx}: " + ("Detailed python syntax explanation. " * 6)

    captured_batches = []

    def fake_gemini_bytes(raw_bytes, mime_type="application/pdf", prompt_text=None, timeout_seconds=20.0):
        with pymupdf.open(stream=raw_bytes, filetype="pdf") as sliced:
            captured_batches.append(len(sliced))
        return "Gemini transcribed skipped pages 9 to 12 cleanly."

    monkeypatch.setattr(vector_store, "_ocr_page_with_rapidocr", fake_rapidocr)
    monkeypatch.setattr(vector_store, "_extract_bytes_with_gemini", fake_gemini_bytes)

    res = vector_store.extract_pdf_text(str(pdf_path))
    assert len(ocr_calls) == 8
    assert captured_batches == [4]  # ONLY pages 9..12 sliced to Gemini
    assert res["engine"] == "pymupdf+rapidocr+gemini_tail"
    assert "Local OCR content on page 1" in res["text"]
    assert "Gemini transcribed skipped pages 9 to 12 cleanly." in res["text"]


def test_rapidocr_poor_sends_full_pages_to_gemini_in_batches(tmp_path, monkeypatch):
    pdf_path = tmp_path / "chalkboard_15p.pdf"
    _make_blank_pdf(pdf_path, 15)

    monkeypatch.setattr(Config, "LOCAL_OCR_ENABLED", True)
    monkeypatch.setattr(Config, "LOCAL_OCR_MAX_PAGES", 8)
    monkeypatch.setattr(Config, "ENABLE_GEMINI_PDF_FALLBACK", True)
    monkeypatch.setattr(Config, "GEMINI_PDF_BATCH_PAGES", 10)
    monkeypatch.setattr(Config, "GEMINI_OCR_API_KEY", "ocr-key-123")

    monkeypatch.setattr(vector_store, "_ocr_page_with_rapidocr", lambda _p, dpi=None: "PYTHON")

    captured_batches = []

    def fake_gemini_bytes(raw_bytes, mime_type="application/pdf", prompt_text=None, timeout_seconds=20.0):
        with pymupdf.open(stream=raw_bytes, filetype="pdf") as sliced:
            captured_batches.append(len(sliced))
        return f"Gemini full batch ({len(captured_batches)}): def snake_pattern(): pass"

    monkeypatch.setattr(vector_store, "_extract_bytes_with_gemini", fake_gemini_bytes)

    res = vector_store.extract_pdf_text(str(pdf_path))
    assert captured_batches == [10, 5]  # All 15 pages batched cleanly (10 + 5)
    assert res["engine"] == "pymupdf+rapidocr+gemini_fallback"
    assert "Gemini full batch (1)" in res["text"]
    assert "Gemini full batch (2)" in res["text"]


def test_config_gemini_ocr_key_fallback(monkeypatch):
    monkeypatch.setattr(Config, "GEMINI_OCR_API_KEY", None)
    monkeypatch.delenv("GEMINI_OCR_API_KEY", raising=False)
    monkeypatch.setattr(Config, "GEMINI_API_KEY", "main-key-abc")
    monkeypatch.setenv("GEMINI_API_KEY", "main-key-abc")
    assert Config.get_gemini_ocr_key() == "main-key-abc"

    monkeypatch.setattr(Config, "GEMINI_OCR_API_KEY", "dedicated-ocr-key")
    assert Config.get_gemini_ocr_key() == "dedicated-ocr-key"
