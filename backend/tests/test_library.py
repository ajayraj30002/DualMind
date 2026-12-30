import io
import os
import sys
import types
import zipfile
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("DISABLE_SEMANTIC_ROUTER", "true")
os.environ.setdefault("DISABLE_NEURAL_MEMORY_EMBED", "true")
os.environ.setdefault("DISABLE_MODEL_WARMUP", "true")
os.environ.setdefault("SUPABASE_URL", "https://example.supabase.co")
os.environ.setdefault("SUPABASE_ANON_KEY", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJyb2xlIjoiYW5vbiJ9.ZHVtbXktc2lnbmF0dXJl")
os.environ.setdefault("JWT_SECRET_KEY", "test-secret-key-for-library")

try:
    import supabase  # noqa: F401
except ImportError:
    _sb = types.ModuleType("supabase")
    _sb.Client = object
    _sb.create_client = lambda *a, **kw: None
    sys.modules["supabase"] = _sb

try:
    import bcrypt  # noqa: F401
except ImportError:
    _bc = types.ModuleType("bcrypt")
    _bc.checkpw = lambda *a, **kw: True
    _bc.hashpw = lambda *a, **kw: b"hashed"
    _bc.gensalt = lambda: b"salt"
    sys.modules["bcrypt"] = _bc

try:
    import jwt  # noqa: F401
except ImportError:
    _jwt = types.ModuleType("jwt")
    _jwt.ExpiredSignatureError = type("ExpiredSignatureError", (Exception,), {})
    _jwt.InvalidTokenError = type("InvalidTokenError", (Exception,), {})
    _jwt.encode = lambda *a, **kw: "stub.jwt.token"
    _jwt.decode = lambda *a, **kw: {"sub": "u_test", "user_id": "u_test"}
    sys.modules["jwt"] = _jwt

from app.auth import get_current_user
from app.config import Config
from app.main import app
from app.services import library_service


class _FakeTableQuery:
    def __init__(self, rows):
        self._rows = list(rows)
        self._filters = []
        self._limit = None

    def select(self, *_args, **_kwargs):
        return self

    def eq(self, key, val):
        self._filters.append((key, val))
        return self

    def order(self, key, **_kwargs):
        self._rows.sort(key=lambda r: r.get(key, 0))
        return self

    def limit(self, n):
        self._limit = n
        return self

    def delete(self):
        return self

    def execute(self):
        matched = [
            row for row in self._rows
            if all(str(row.get(k)) == str(v) for k, v in self._filters)
        ]
        if self._limit is not None:
            matched = matched[: self._limit]
        return SimpleNamespace(data=matched)


class _FakeSupabase:
    def __init__(self, tables):
        self._tables = tables

    def table(self, name):
        return _FakeTableQuery(self._tables.get(name, []))


def test_pdf_and_docx_artifact_lifecycle_and_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "UPLOAD_DIR", str(tmp_path))

    pdf_art = library_service.create_artifact(
        user_id="user_a",
        title="Q4 Risk Summary",
        content=(
            "# Executive Summary\n\n- Key finding **one**\n- Key finding `two`\n\n"
            "| Metric | Value |\n| --- | --- |\n| ROE | +10.9% |\n\n"
            "```python\nprint('ok')\n```"
        ),
        fmt="pdf",
        sources=[{"title": "Policy.pdf", "url": ""}],
    )
    assert pdf_art["format"] == "pdf"
    assert pdf_art["size_bytes"] > 500
    pdf_path, pdf_dl_name, pdf_mime = library_service.resolve_artifact_download("user_a", pdf_art["id"])
    assert pdf_path.read_bytes().startswith(b"%PDF")
    assert pdf_dl_name.endswith(".pdf")
    assert pdf_mime == "application/pdf"

    import pymupdf
    with pymupdf.open(str(pdf_path)) as doc:
        page_text = doc[0].get_text()
        assert "ROE" in page_text
        assert "Page 1 of 1" in page_text

    docx_art = library_service.create_artifact(
        user_id="user_a",
        title="Vendor Brief",
        content="## Overview\n\n- Term 24 months\n- Uptime 99.9%\n\n| Item | Status |\n| --- | --- |\n| SLA | Verified |",
        fmt="docx",
        sources=[{"title": "Reuters", "url": "https://reuters.com/example"}],
    )
    assert docx_art["format"] == "docx"
    docx_path, docx_dl_name, _ = library_service.resolve_artifact_download("user_a", docx_art["id"])
    assert docx_dl_name.endswith(".docx")
    with zipfile.ZipFile(io.BytesIO(docx_path.read_bytes())) as zf:
        assert "word/document.xml" in zf.namelist()
        xml_body = zf.read("word/document.xml").decode("utf-8")
        assert "Vendor Brief" in xml_body
        assert "Term 24 months" in xml_body
        assert "<w:tbl>" in xml_body
        assert "Verified" in xml_body

    # Cross-user isolation
    assert library_service.list_artifacts("user_b") == []
    with pytest.raises(FileNotFoundError):
        library_service.resolve_artifact_download("user_b", pdf_art["id"])
    assert library_service.delete_artifact("user_b", pdf_art["id"]) is False

    # Owner delete removes file
    assert library_service.delete_artifact("user_a", pdf_art["id"]) is True
    assert not pdf_path.exists()
    assert len(library_service.list_artifacts("user_a")) == 1


def test_user_file_download_prefers_original_and_falls_back_to_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "UPLOAD_DIR", str(tmp_path))

    persisted_path = library_service.get_user_file_path("user_1", "notes.pdf")
    persisted_path.write_bytes(b"%PDF-1.4 original-content")

    fake_db = _FakeSupabase({
        "user_documents": [
            {"id": "doc_orig", "user_id": "user_1", "filename": "notes.pdf", "chunk_count": 3, "uploaded_at": "2026-12-27T10:00:00Z"},
            {"id": "doc_legacy", "user_id": "user_1", "filename": "legacy.docx", "chunk_count": 2, "uploaded_at": "2026-12-26T10:00:00Z"},
            {"id": "doc_other", "user_id": "user_2", "filename": "secret.pdf", "chunk_count": 1, "uploaded_at": "2026-12-27T10:00:00Z"},
        ],
        "document_chunks": [
            {"user_id": "user_1", "filename": "legacy.docx", "chunk_index": 0, "content": "First legacy paragraph."},
            {"user_id": "user_1", "filename": "legacy.docx", "chunk_index": 1, "content": "Second legacy paragraph."},
        ],
    })

    files = library_service.list_user_files_enriched("user_1", fake_db)
    assert [f["id"] for f in files] == ["doc_orig", "doc_legacy"]
    assert files[0]["has_original"] is True
    assert files[0]["size_bytes"] == len(b"%PDF-1.4 original-content")
    assert files[1]["has_original"] is False

    path, dl_name, _, raw = library_service.resolve_user_file_download("user_1", "doc_orig", fake_db)
    assert path == persisted_path
    assert dl_name == "notes.pdf"
    assert raw is None

    path2, dl_name2, mime2, raw2 = library_service.resolve_user_file_download("user_1", "doc_legacy", fake_db)
    assert path2 is None
    assert dl_name2 == "legacy_extracted.txt"
    assert mime2.startswith("text/plain")
    assert b"First legacy paragraph." in raw2 and b"Second legacy paragraph." in raw2

    # Cross-user access denied
    with pytest.raises(FileNotFoundError):
        library_service.resolve_user_file_download("user_1", "doc_other", fake_db)


def test_detect_requested_artifact_format():
    assert library_service.detect_requested_artifact_format("Create a PDF report summarizing these findings") == "pdf"
    assert library_service.detect_requested_artifact_format("Please generate a Word document report of our notes") == "docx"
    assert library_service.detect_requested_artifact_format("Export this comparison as a docx") == "docx"
    assert library_service.detect_requested_artifact_format("Export this comparison table as a CSV") == "csv"
    assert library_service.detect_requested_artifact_format("Generate a csv spreadsheet of the metrics") == "csv"
    assert library_service.detect_requested_artifact_format("What does my PDF say about revenue?") is None
    assert library_service.detect_requested_artifact_format("Summarize this PDF") is None

    spec = library_service.detect_requested_artifact_spec(
        "analyse these large pdf and make a 4 page note in pdf format"
    )
    assert spec == {"format": "pdf", "target_pages": 4}


def test_csv_artifact_creation_from_table_and_prose(tmp_path, monkeypatch):
    import csv
    import io

    monkeypatch.setattr(Config, "UPLOAD_DIR", str(tmp_path))

    md_table = (
        "## Comparison\n\n"
        "| Protocol | Token | Best For |\n"
        "|---|---|---|\n"
        "| **OAuth 2.0** | Access Token | Authorization |\n"
        "| **OIDC** | ID Token | Authentication |\n"
    )
    art_table = library_service.create_artifact(
        user_id="user_csv",
        title="Auth Protocol Comparison",
        content=md_table,
        fmt="csv",
        sources=[
            {"title": "OAuth RFC", "url": "https://oauth.net"},
            {"title": "OAuth RFC", "url": "https://oauth.net"},
        ],
    )
    assert art_table["format"] == "csv"
    assert art_table["filename"].endswith(".csv")
    csv_path, dl_name, dl_mime = library_service.resolve_artifact_download("user_csv", art_table["id"])
    assert dl_name.endswith(".csv")
    assert dl_mime.startswith("text/csv")
    raw_csv = csv_path.read_text(encoding="utf-8-sig")
    rows = list(csv.reader(io.StringIO(raw_csv)))
    assert rows[0] == ["Protocol", "Token", "Best For"]
    assert rows[1] == ["OAuth 2.0", "Access Token", "Authorization"]
    assert rows[2] == ["OIDC", "ID Token", "Authentication"]
    assert rows.count(["OAuth RFC", "https://oauth.net"]) == 1

    art_prose = library_service.create_artifact(
        user_id="user_csv",
        title="Notes Export",
        content="## Overview\n- Key item one\n- Key item two",
        fmt="csv",
    )
    prose_path, _, _ = library_service.resolve_artifact_download("user_csv", art_prose["id"])
    prose_rows = list(csv.reader(io.StringIO(prose_path.read_text(encoding="utf-8-sig"))))
    assert prose_rows[0] == ["Section", "Content"]
    assert ["Overview", "Key item one"] in prose_rows


def test_library_fastapi_endpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "UPLOAD_DIR", str(tmp_path))
    fake_db = _FakeSupabase({
        "user_documents": [
            {"id": "d1", "user_id": "u_test", "filename": "brief.txt", "chunk_count": 1, "uploaded_at": "2026-12-27T12:00:00Z"},
        ],
        "document_chunks": [],
    })
    library_service.get_user_file_path("u_test", "brief.txt").write_bytes(b"Hello uploaded file")
    created_art = library_service.create_artifact(
        user_id="u_test",
        title="API Test Report",
        content="## Finding\n\nAll checks passed.",
        fmt="pdf",
    )
    art_id = created_art["id"]

    import app.main as main_mod
    monkeypatch.setattr(main_mod, "supabase", fake_db)
    app.dependency_overrides[get_current_user] = lambda: {"user_id": "u_test", "email": "u@example.com"}

    try:
        client = TestClient(app)
        manual_res = client.post(
            "/library/artifacts",
            json={"title": "Manual Blocked", "content": "x", "format": "pdf"},
        )
        assert manual_res.status_code in (404, 405)

        list_res = client.get("/library")
        assert list_res.status_code == 200
        body = list_res.json()
        assert len(body["files"]) == 1 and body["files"][0]["filename"] == "brief.txt"
        assert len(body["artifacts"]) == 1 and body["artifacts"][0]["id"] == art_id

        dl_file = client.get("/library/files/d1/download")
        assert dl_file.status_code == 200
        assert dl_file.content == b"Hello uploaded file"
        assert dl_file.headers.get("x-content-type-options") == "nosniff"

        dl_art = client.get(f"/library/artifacts/{art_id}/download")
        assert dl_art.status_code == 200
        assert dl_art.content.startswith(b"%PDF")

        del_res = client.delete(f"/library/artifacts/{art_id}")
        assert del_res.status_code == 200
        assert client.get("/library").json()["artifacts"] == []
    finally:
        app.dependency_overrides.clear()


def test_artifacts_persist_in_db_and_survive_ephemeral_disk_wipe(tmp_path, monkeypatch):
    import shutil

    upload_dir = tmp_path / "uploads"
    db_file = tmp_path / "artifacts_persist.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    monkeypatch.setattr(Config, "UPLOAD_DIR", str(upload_dir))
    monkeypatch.setattr(Config, "SUPABASE_DB_URL", db_url)
    library_service._ARTIFACT_DB_ENGINES.clear()
    library_service._ARTIFACT_TABLES_READY.clear()

    csv_art = library_service.create_artifact(
        user_id="user_persist",
        title="Postgres vs MySQL vs SQLite",
        content="| DB | License |\n|---|---|\n| PostgreSQL | PostgreSQL License |\n| SQLite | Public Domain |",
        fmt="csv",
        session_id="sess_1",
        sources=[{"title": "Bench", "url": "https://example.com"}],
    )
    pdf_art = library_service.create_artifact(
        user_id="user_persist",
        title="Deep Research Briefing",
        content="## Summary\n\nAll storage survived container restart.",
        fmt="pdf",
        session_id="sess_1",
    )

    # Simulate HF Spaces / Render rebuild wiping ephemeral container disk completely
    shutil.rmtree(upload_dir, ignore_errors=True)
    assert not upload_dir.exists()

    # Metadata stays intact across disk wipe
    listed = library_service.list_artifacts("user_persist")
    assert {a["id"] for a in listed} == {csv_art["id"], pdf_art["id"]}
    assert library_service.list_artifacts("other_user") == []

    # Downloading re-materializes exact binary payloads from DB
    csv_path, csv_name, _ = library_service.resolve_artifact_download("user_persist", csv_art["id"])
    assert csv_name.endswith(".csv")
    assert "PostgreSQL" in csv_path.read_text(encoding="utf-8-sig")

    pdf_path, pdf_name, _ = library_service.resolve_artifact_download("user_persist", pdf_art["id"])
    assert pdf_name.endswith(".pdf")
    assert pdf_path.read_bytes().startswith(b"%PDF")

    with pytest.raises(FileNotFoundError):
        library_service.resolve_artifact_download("other_user", csv_art["id"])

    assert library_service.delete_artifact("user_persist", csv_art["id"]) is True
    assert [a["id"] for a in library_service.list_artifacts("user_persist")] == [pdf_art["id"]]

