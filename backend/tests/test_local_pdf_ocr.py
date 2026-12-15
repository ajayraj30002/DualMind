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


def test_extract_pdf_text_digital_scanned_mixed_and_encrypted(tmp_path: Path):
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

    # 2. Pure scanned/image-only PDF (no selectable text layer -> triggers RapidOCR locally)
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
    assert res_scanned["engine"] == "pymupdf+rapidocr"
    assert res_scanned["ocr_pages"] == 1
    upper_scan = res_scanned["text"].upper()
    assert "INVOICE" in upper_scan
    assert "CBIC" in upper_scan or "CREDIT" in upper_scan

    # 3. Mixed PDF: Page 1 digital + Page 2 watermarked scan -> OCR runs ONLY on Page 2
    mixed_pdf = tmp_path / "mixed.pdf"
    with pymupdf.open() as doc:
        p1 = doc.new_page()
        p1.insert_text((72, 72), "Executive Overview: This report covers Q4 regulatory compliance updates across regions.", fontsize=13)
        p2 = doc.new_page(width=900, height=360)
        p2.insert_text((36, 20), "Page 2", fontsize=10)  # small header watermark (< 120 chars) + full image
        p2.insert_image(pymupdf.Rect(0, 40, 900, 360), stream=img_bytes)
        doc.save(str(mixed_pdf))

    res_mixed = vector_store.extract_pdf_text(str(mixed_pdf))
    assert res_mixed["engine"] == "pymupdf+rapidocr"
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
