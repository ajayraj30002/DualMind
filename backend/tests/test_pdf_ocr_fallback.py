from pathlib import Path
import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from app import main, vector_store
from app.services.model_service import model_service
from app.auth import get_current_user
from app.config import Config, _resolve_gemini_key


def _make_blank_pdf(path: Path, num_pages: int) -> None:
    doc = pymupdf.open()
    for _ in range(num_pages):
        doc.new_page(width=400, height=300)
    doc.save(str(path))
    doc.close()


def test_config_gemini_ocr_key_strictly_isolated(monkeypatch):
    monkeypatch.setattr(Config, "GEMINI_OCR_API_KEY", None)
    monkeypatch.delenv("GEMINI_OCR_API_KEY", raising=False)
    monkeypatch.setattr(Config, "GEMINI_API_KEY", "main-key-abc")
    monkeypatch.setenv("GEMINI_API_KEY", "main-key-abc")
    assert Config.get_gemini_ocr_key() is None

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_OCR_API_KEY", "dedicated-ocr-key")
    assert _resolve_gemini_key() is None
    assert Config.get_gemini_ocr_key() == "dedicated-ocr-key"


def test_missing_ocr_key_raises_503_and_upload_surfaces_detail(monkeypatch, tmp_path):
    pdf_path = tmp_path / "scanned.pdf"
    _make_blank_pdf(pdf_path, 2)

    monkeypatch.setattr(Config, "GEMINI_OCR_API_KEY", None)
    monkeypatch.delenv("GEMINI_OCR_API_KEY", raising=False)
    monkeypatch.setattr(Config, "GEMINI_API_KEY", "main-key-should-not-be-used")

    with pytest.raises(vector_store.GeminiOCRError) as exc_info:
        vector_store.extract_pdf_text(str(pdf_path))
    assert exc_info.value.status_code == 503
    assert "GEMINI_OCR_API_KEY" in str(exc_info.value)

    main.app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "user-ocr-test",
        "email": "ocr@example.com",
    }
    try:
        client = TestClient(main.app)
        with open(pdf_path, "rb") as f:
            resp = client.post(
                "/upload",
                files={"file": ("scanned.pdf", f, "application/pdf")},
            )
        assert resp.status_code == 503
        assert "GEMINI_OCR_API_KEY" in resp.json()["detail"]
    finally:
        main.app.dependency_overrides.clear()


def test_ocr_http_429_surfaces_error_without_touching_model_service(monkeypatch, tmp_path):
    pdf_path = tmp_path / "scanned_429.pdf"
    _make_blank_pdf(pdf_path, 1)

    monkeypatch.setattr(Config, "GEMINI_OCR_API_KEY", "ocr-key-429")
    monkeypatch.setattr(Config, "GEMINI_API_KEY", "main-chat-key")

    class _FakeResponse:
        status_code = 429
        text = '{"error": {"message": "Quota exceeded for OCR key"}}'

        @staticmethod
        def json():
            return {"error": {"message": "Quota exceeded for OCR key"}}

    _orig_client_post = httpx.Client.post

    def _fake_client_post(self, url, *args, **kwargs):
        if "generativelanguage.googleapis.com" in str(url):
            return _FakeResponse()
        return _orig_client_post(self, url, *args, **kwargs)

    monkeypatch.setattr(httpx.Client, "post", _fake_client_post)
    monkeypatch.setattr(httpx, "post", lambda url, *args, **kwargs: _FakeResponse())

    before_cooldowns = dict(model_service._model_cooldowns)

    with pytest.raises(vector_store.GeminiOCRError) as exc_info:
        vector_store.extract_pdf_text(str(pdf_path))
    assert exc_info.value.status_code == 429

    after_cooldowns = dict(model_service._model_cooldowns)
    assert after_cooldowns == before_cooldowns

    main.app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "user-ocr-429",
        "email": "ocr@example.com",
    }
    try:
        client = TestClient(main.app)
        with open(pdf_path, "rb") as f:
            resp = client.post(
                "/upload",
                files={"file": ("scanned_429.pdf", f, "application/pdf")},
            )
        assert resp.status_code == 429
        assert "detail" in resp.json() and resp.json()["detail"]
    finally:
        main.app.dependency_overrides.clear()


def test_scanned_pdf_batches_with_gemini_ocr_only(tmp_path, monkeypatch):
    pdf_path = tmp_path / "chalkboard_15p.pdf"
    _make_blank_pdf(pdf_path, 15)

    monkeypatch.setattr(Config, "GEMINI_PDF_BATCH_PAGES", 10)
    monkeypatch.setattr(Config, "GEMINI_OCR_API_KEY", "ocr-key-123")

    captured_batches = []

    def fake_gemini_bytes(raw_bytes, mime_type="application/pdf", prompt_text=None, timeout_seconds=25.0):
        with pymupdf.open(stream=raw_bytes, filetype="pdf") as sliced:
            captured_batches.append(len(sliced))
        return f"Gemini full batch ({len(captured_batches)}): def snake_pattern(): pass"

    monkeypatch.setattr(vector_store, "_extract_bytes_with_gemini", fake_gemini_bytes)

    res = vector_store.extract_pdf_text(str(pdf_path))
    assert captured_batches == [10, 5]
    assert res["engine"] == "gemini_ocr"
    assert res["ocr_pages"] == 15
    assert "Gemini full batch (1)" in res["text"]
    assert "Gemini full batch (2)" in res["text"]


def test_mixed_pdf_merges_native_and_gemini_ocr(tmp_path, monkeypatch):
    pdf_path = tmp_path / "mixed.pdf"
    with pymupdf.open() as doc:
        p1 = doc.new_page()
        p1.insert_text(
            (72, 72),
            "Page 1 Native Digital Text: Detailed explanation of Python dictionaries and hash tables.",
            fontsize=13,
        )
        doc.new_page(width=400, height=300)  # Page 2 blank/scanned -> needs OCR
        doc.save(str(pdf_path))

    monkeypatch.setattr(Config, "GEMINI_PDF_BATCH_PAGES", 10)
    monkeypatch.setattr(Config, "GEMINI_OCR_API_KEY", "ocr-key-123")

    captured_batches = []

    def fake_gemini_bytes(raw_bytes, mime_type="application/pdf", prompt_text=None, timeout_seconds=25.0):
        with pymupdf.open(stream=raw_bytes, filetype="pdf") as sliced:
            captured_batches.append(len(sliced))
        return "OCR Page 2: Python list comprehension example [x*x for x in range(5)]."

    monkeypatch.setattr(vector_store, "_extract_bytes_with_gemini", fake_gemini_bytes)

    res = vector_store.extract_pdf_text(str(pdf_path))
    assert captured_batches == [1]
    assert res["engine"] == "pymupdf+gemini_ocr"
    assert res["ocr_pages"] == 1
    assert "Page 1 Native Digital Text" in res["text"]
    assert "Python list comprehension example" in res["text"]
