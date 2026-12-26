"""Security hardening tests for IDOR ownership, secret sanitization, auth rate-limiting, and token revocation."""
from __future__ import annotations

import os
import sys
import types
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("DISABLE_SEMANTIC_ROUTER", "true")
os.environ.setdefault("DISABLE_NEURAL_MEMORY_EMBED", "true")
os.environ.setdefault("DISABLE_MODEL_WARMUP", "true")
os.environ.setdefault("SUPABASE_URL", "https://example.supabase.co")
os.environ.setdefault("SUPABASE_ANON_KEY", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJyb2xlIjoiYW5vbiJ9.ZHVtbXktc2lnbmF0dXJl")
os.environ.setdefault("JWT_SECRET_KEY", "test-secret-key-for-security-tests")

from tests.test_session_persistence import _FakeSupabase
from app import auth, main
from app.auth import get_current_user
from app.config import sanitize_error_message


def test_sanitize_error_message_redacts_keys_and_bearer():
    raw = (
        "ConnectError at https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
        "?key=AIzaSyDummySecretValue1234567890 with Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abc.def"
    )
    cleaned = sanitize_error_message(raw)
    assert "AIzaSyDummySecretValue1234567890" not in cleaned
    assert "eyJhbGciOiJIUzI1NiJ9.abc.def" not in cleaned
    assert "[REDACTED" in cleaned


def test_no_gemini_key_query_param_in_source_urls():
    app_dir = BACKEND_DIR / "app"
    offenders = []
    for path in app_dir.rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        for idx, line in enumerate(text.splitlines(), 1):
            if "?key=" in line or "&key=" in line:
                offenders.append(f"{path.name}:{idx}: {line.strip()}")
    assert not offenders, f"Found Gemini key query parameter in URL(s): {offenders}"


def test_delete_session_prevents_cross_user_message_wipe(monkeypatch):
    fake_db = _FakeSupabase()
    fake_db.tables["chat_sessions"].append(
        {"id": "victim_sess", "user_id": "victim_user", "title": "Private", "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-01T00:00:00Z"}
    )
    fake_db.tables["chat_messages"].append(
        {"id": 1, "session_id": "victim_sess", "role": "user", "content": "Sensitive note", "created_at": "2026-01-01T00:00:01Z"}
    )
    monkeypatch.setattr(main, "supabase", fake_db)
    main.app.dependency_overrides[get_current_user] = lambda: {"user_id": "attacker_user", "email": "attacker@example.com"}
    try:
        client = TestClient(main.app)
        res = client.delete("/chat/sessions/victim_sess")
        assert res.status_code == 404
        assert len(fake_db.tables["chat_messages"]) == 1
        assert len(fake_db.tables["chat_sessions"]) == 1
    finally:
        main.app.dependency_overrides.clear()


def test_attach_document_prevents_cross_user_session_linking(monkeypatch):
    fake_db = _FakeSupabase()
    fake_db.tables["chat_sessions"].append(
        {"id": "victim_sess", "user_id": "victim_user", "title": "Private", "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-01T00:00:00Z"}
    )
    fake_db.tables["user_documents"].append(
        {"id": "doc_1", "user_id": "attacker_user", "filename": "attacker.pdf"}
    )
    monkeypatch.setattr(main, "supabase", fake_db)
    main.app.dependency_overrides[get_current_user] = lambda: {"user_id": "attacker_user", "email": "attacker@example.com"}
    try:
        client = TestClient(main.app)
        res = client.post("/chat/sessions/victim_sess/attach", params={"filename": "attacker.pdf"})
        assert res.status_code == 404
        assert fake_db.tables["session_documents"] == []
    finally:
        main.app.dependency_overrides.clear()


def test_refresh_token_rotation_revokes_previous_jti_and_logout_revokes(monkeypatch):
    fake_db = _FakeSupabase()
    fake_db.tables.setdefault("users", []).append({"id": "usr_sec_1", "email": "sec@example.com", "is_verified": True})
    monkeypatch.setattr(auth, "supabase", fake_db)

    with auth._AUTH_LOCK:
        auth._REVOKED_REFRESH_JTIS.clear()

    # Deterministic encode/decode working identically with or without PyJWT installed
    issued: dict[str, dict] = {}
    counter = {"n": 0}

    def fake_encode(payload, *_a, **_kw):
        counter["n"] += 1
        tok = f"jwt-{payload.get('type')}-{counter['n']}"
        issued[tok] = dict(payload)
        return tok

    def fake_decode(tok, *_a, **_kw):
        if tok not in issued:
            raise auth.jwt.InvalidTokenError("unknown")
        return dict(issued[tok])

    monkeypatch.setattr(auth.jwt, "encode", fake_encode)
    monkeypatch.setattr(auth.jwt, "decode", fake_decode)

    tok = auth.create_refresh_token({"sub": "usr_sec_1", "email": "sec@example.com"})
    client = TestClient(main.app)

    # First refresh succeeds and consumes jti
    res1 = client.post("/auth/refresh", json={"refresh_token": tok})
    assert res1.status_code == 200
    rotated_tok = res1.json()["refresh_token"]
    assert rotated_tok != tok

    # Replay of consumed token must fail
    res_replay = client.post("/auth/refresh", json={"refresh_token": tok})
    assert res_replay.status_code == 401

    # Logout revokes rotated token
    res_logout = client.post("/auth/logout", json={"refresh_token": rotated_tok})
    assert res_logout.status_code == 200
    res_after_logout = client.post("/auth/refresh", json={"refresh_token": rotated_tok})
    assert res_after_logout.status_code == 401


def test_signin_rate_limit_blocks_repeated_failures(monkeypatch):
    fake_db = _FakeSupabase()
    monkeypatch.setattr(main, "supabase", fake_db)
    with auth._AUTH_LOCK:
        auth._SIGNIN_FAILURES.clear()

    client = TestClient(main.app)
    for _ in range(10):
        r = client.post("/auth/signin", json={"email": "victim@example.com", "password": "wrong"})
        assert r.status_code == 401

    r_blocked = client.post("/auth/signin", json={"email": "victim@example.com", "password": "wrong"})
    assert r_blocked.status_code == 429


def test_otp_lockout_deletes_after_max_failures(monkeypatch):
    fake_db = _FakeSupabase()
    expires = (datetime.utcnow() + timedelta(minutes=5)).isoformat()
    fake_db.tables.setdefault("otp_verifications", []).append(
        {"email": "otp@example.com", "otp": "654321", "expires_at": expires}
    )
    monkeypatch.setattr(auth, "supabase", fake_db)
    with auth._AUTH_LOCK:
        auth._OTP_FAILURES.clear()

    for _ in range(5):
        assert auth.verify_otp("otp@example.com", "000000") is False

    # Record deleted on 5th failed attempt, even valid code now fails
    assert fake_db.tables["otp_verifications"] == []
    assert auth.verify_otp("otp@example.com", "654321") is False


def test_generate_otp_format_and_missing_jwt_secret(monkeypatch):
    otp = auth.generate_otp()
    assert len(otp) == 6 and otp.isdigit() and 100000 <= int(otp) <= 999999

    monkeypatch.setattr(auth.Config, "JWT_SECRET_KEY", None)
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
    with pytest.raises(HTTPException) as exc_info:
        auth.create_access_token({"sub": "u1", "email": "u1@example.com"})
    assert exc_info.value.status_code == 500


def test_google_oidc_signin_only_and_security_guards(monkeypatch):
    from google.oauth2 import id_token as google_id_token

    fake_db = _FakeSupabase()
    fake_db.tables["users"] = [
        {"id": "usr_existing_1", "email": "ajay@company.com", "is_verified": True},
        {"id": "usr_unverified_2", "email": "locked@company.com", "is_verified": False},
    ]
    monkeypatch.setattr(main, "supabase", fake_db)
    monkeypatch.setattr(auth, "supabase", fake_db)
    with auth._AUTH_LOCK:
        auth._SIGNIN_FAILURES.clear()

    client = TestClient(main.app)

    # 1. Config endpoint disabled when GOOGLE_CLIENT_ID is missing
    monkeypatch.setattr(auth.Config, "GOOGLE_CLIENT_ID", None)
    monkeypatch.delenv("GOOGLE_CLIENT_ID", raising=False)
    cfg_off = client.get("/auth/google/config")
    assert cfg_off.status_code == 200
    assert cfg_off.json() == {"enabled": False, "client_id": None}

    # 2. Config endpoint enabled when GOOGLE_CLIENT_ID is set
    monkeypatch.setattr(auth.Config, "GOOGLE_CLIENT_ID", "123456-test.apps.googleusercontent.com")
    cfg_on = client.get("/auth/google/config")
    assert cfg_on.status_code == 200
    assert cfg_on.json() == {
        "enabled": True,
        "client_id": "123456-test.apps.googleusercontent.com",
    }

    fake_claims = {}

    def fake_verify_oauth2(token, req, audience=None, clock_skew_in_seconds=10):
        assert audience == "123456-test.apps.googleusercontent.com"
        return dict(fake_claims)

    monkeypatch.setattr(google_id_token, "verify_oauth2_token", fake_verify_oauth2)

    # 3. Malformed token rejected before verifier call
    bad_fmt = client.post("/auth/google", json={"id_token": "not-a-jwt"})
    assert bad_fmt.status_code == 401

    # 4. Untrusted issuer rejected
    fake_claims = {
        "iss": "https://evil.example.com",
        "aud": "123456-test.apps.googleusercontent.com",
        "email": "ajay@company.com",
        "email_verified": True,
        "sub": "g-1",
    }
    bad_iss = client.post("/auth/google", json={"id_token": "hdr.pay.sig"})
    assert bad_iss.status_code == 401

    # 5. Unverified Google email rejected
    fake_claims = {
        "iss": "https://accounts.google.com",
        "aud": "123456-test.apps.googleusercontent.com",
        "email": "ajay@company.com",
        "email_verified": False,
        "sub": "g-1",
    }
    bad_verified = client.post("/auth/google", json={"id_token": "hdr.pay.sig"})
    assert bad_verified.status_code == 403

    # 6. Unknown email strictly rejected (sign-in only, NO auto user creation)
    fake_claims = {
        "iss": "https://accounts.google.com",
        "aud": "123456-test.apps.googleusercontent.com",
        "email": "outsider@gmail.com",
        "email_verified": True,
        "sub": "g-unknown",
    }
    unknown_res = client.post("/auth/google", json={"id_token": "hdr.pay.sig"})
    assert unknown_res.status_code == 403
    assert "sign-up is disabled" in unknown_res.json()["detail"].lower()
    assert len(fake_db.tables["users"]) == 2

    # 7. Existing disabled/unverified DB user rejected
    fake_claims = {
        "iss": "accounts.google.com",
        "aud": "123456-test.apps.googleusercontent.com",
        "email": "locked@company.com",
        "email_verified": True,
        "sub": "g-2",
    }
    locked_res = client.post("/auth/google", json={"id_token": "hdr.pay.sig"})
    assert locked_res.status_code == 403

    # 8. Valid existing workspace user succeeds and receives DualMind JWTs (normal auth continues)
    fake_claims = {
        "iss": "https://accounts.google.com",
        "aud": "123456-test.apps.googleusercontent.com",
        "azp": "123456-test.apps.googleusercontent.com",
        "email": "Ajay@Company.com",
        "email_verified": True,
        "sub": "g-1",
        "name": "Ajay",
    }
    ok_res = client.post("/auth/google", json={"id_token": "hdr.pay.sig"})
    assert ok_res.status_code == 200
    body = ok_res.json()
    assert body["user_id"] == "usr_existing_1"
    assert body["email"] == "ajay@company.com"
    assert body["access_token"]
    assert body["refresh_token"]
    assert len(fake_db.tables["users"]) == 2

    # Issued access token authenticates /auth/me cleanly (handle offline PyJWT stub if PyJWT is absent locally)
    if getattr(auth.jwt, "__file__", None) is None:
        monkeypatch.setattr(
            auth.jwt,
            "decode",
            lambda token, *a, **kw: (
                {"sub": "usr_existing_1", "email": "ajay@company.com", "type": "access"}
                if token == body["access_token"]
                else {}
            ),
        )
    me_res = client.get("/auth/me", headers={"Authorization": f"Bearer {body['access_token']}"})
    assert me_res.status_code == 200
    assert me_res.json() == {"user_id": "usr_existing_1", "email": "ajay@company.com"}

