"""End-to-end persistence tests for chat sessions and SSE message saving."""
from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("DISABLE_SEMANTIC_ROUTER", "true")
os.environ.setdefault("DISABLE_NEURAL_MEMORY_EMBED", "true")
os.environ.setdefault("DISABLE_MODEL_WARMUP", "true")
os.environ.setdefault("SUPABASE_URL", "https://example.supabase.co")
os.environ.setdefault("SUPABASE_ANON_KEY", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJyb2xlIjoiYW5vbiJ9.ZHVtbXktc2lnbmF0dXJl")
os.environ.setdefault("JWT_SECRET_KEY", "test-secret-key-for-sessions")

# Stub optional runtime deps (supabase / bcrypt / jwt) only when absent in minimal environments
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
    _jwt.encode = lambda *a, **kw: "test.jwt.token"
    _jwt.decode = lambda *a, **kw: {"sub": "usr_test_1", "email": "ajay@example.com"}
    sys.modules["jwt"] = _jwt

if "app.rag.closed_domain" not in sys.modules:
    _cd = types.ModuleType("app.rag.closed_domain")
    _cd.search_closed_domain = lambda q, uid, top_k=5, filename=None: []
    _cd.supabase = None
    sys.modules["app.rag.closed_domain"] = _cd

if "app.rag.open_domain" not in sys.modules:
    _od = types.ModuleType("app.rag.open_domain")
    _od.search_open_domain = lambda q, top_k=3: []
    sys.modules["app.rag.open_domain"] = _od

from app import main
from app.auth import get_current_user


class _FakeQuery:
    def __init__(self, tables: dict[str, list[dict]], table_name: str) -> None:
        self._tables = tables
        self._table_name = table_name
        self._op = "select"
        self._filters: list[tuple[str, str, object]] = []
        self._payload = None
        self._limit = None
        self._order_col = None
        self._order_desc = False
        self._counter_key = f"_seq_{table_name}"

    def select(self, *_args):
        self._op = "select"
        return self

    def insert(self, payload):
        self._op = "insert"
        self._payload = payload
        return self

    def update(self, payload):
        self._op = "update"
        self._payload = payload
        return self

    def delete(self):
        self._op = "delete"
        return self

    def eq(self, col, val):
        self._filters.append(("eq", col, val))
        return self

    def in_(self, col, vals):
        self._filters.append(("in", col, set(vals)))
        return self

    def order(self, col, desc=False):
        self._order_col = col
        self._order_desc = desc
        return self

    def limit(self, n):
        self._limit = n
        return self

    def _matches(self, row: dict) -> bool:
        for op, col, val in self._filters:
            if op == "eq" and row.get(col) != val:
                return False
            if op == "in" and row.get(col) not in val:
                return False
        return True

    def execute(self):
        rows = self._tables.setdefault(self._table_name, [])
        if self._op == "insert":
            items = self._payload if isinstance(self._payload, list) else [self._payload]
            inserted = []
            for item in items:
                seq = len(rows) + 1
                row = dict(item)
                row.setdefault("id", f"{self._table_name}_{seq}")
                if row.get("created_at") in (None, "now()"):
                    row["created_at"] = f"2026-12-15T21:00:{seq:02d}+00:00"
                if row.get("updated_at") in (None, "now()"):
                    row["updated_at"] = f"2026-12-15T21:00:{seq:02d}+00:00"
                rows.append(row)
                inserted.append(dict(row))
            return types.SimpleNamespace(data=inserted)

        if self._op == "update":
            updated = []
            for row in rows:
                if self._matches(row):
                    for k, v in (self._payload or {}).items():
                        row[k] = "2026-12-15T21:05:00+00:00" if v == "now()" else v
                    updated.append(dict(row))
            return types.SimpleNamespace(data=updated)

        if self._op == "delete":
            kept = [r for r in rows if not self._matches(r)]
            self._tables[self._table_name] = kept
            return types.SimpleNamespace(data=[])

        out = [dict(r) for r in rows if self._matches(r)]
        if self._order_col:
            out.sort(key=lambda r: r.get(self._order_col) or "", reverse=self._order_desc)
        if self._limit is not None:
            out = out[: self._limit]
        return types.SimpleNamespace(data=out)


class _FakeSupabase:
    def __init__(self) -> None:
        self.tables: dict[str, list[dict]] = {
            "chat_sessions": [],
            "chat_messages": [],
            "session_documents": [],
            "user_documents": [],
        }

    def table(self, name: str):
        return _FakeQuery(self.tables, name)


def test_stream_persists_session_and_both_messages_before_done_and_survives_refresh(monkeypatch):
    fake_sb = _FakeSupabase()
    monkeypatch.setattr(main, "supabase", fake_sb)
    main._SESSION_CONTEXT_CACHE.clear()
    main.app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "usr_test_1",
        "email": "ajay@example.com",
    }

    async def fake_stream(**_kwargs):
        yield {
            "type": "metadata",
            "search_type_used": "Web Search",
            "sources": [{"type": "Web Search", "title": "Karpathy", "url": "https://karpathy.ai/", "content": "Founder of Eureka Labs."}],
            "routing_metadata": {},
        }
        yield {"type": "token", "chunk": "Hello! Everything is saved reliably across reloads [1]."}
        yield {
            "type": "done",
            "full_answer": "Hello! Everything is saved reliably across reloads [1].",
            "sources": [{"type": "Web Search", "title": "Karpathy", "url": "https://karpathy.ai/", "content": "Founder of Eureka Labs."}],
            "search_type_used": "Web Search",
            "routing_metadata": {},
        }

    monkeypatch.setattr(main, "hybrid_search_stream", fake_stream)
    monkeypatch.setattr(main, "_finalize_memory_turn_background", lambda *a, **kw: None)

    try:
        client = TestClient(main.app)

        # 1. Create session (as frontend does before first message)
        create_res = client.post("/chat/sessions", json={"title": "Hello test chat"})
        assert create_res.status_code == 200
        sess_id = create_res.json()["session"]["id"]

        # 2. Stream message and verify DB already has BOTH user + assistant messages BEFORE done arrives
        seen_done = False
        with client.stream(
            "POST",
            f"/chat/sessions/{sess_id}/messages/stream",
            json={"question": "Hello test chat", "search_type": "hybrid", "incognito": False},
        ) as resp:
            assert resp.status_code == 200
            for raw_line in resp.iter_lines():
                if not raw_line or not raw_line.startswith("data:"):
                    continue
                ev = json.loads(raw_line[5:].strip())
                if ev["type"] == "done":
                    seen_done = True
                    # Immediately check persisted messages before exiting stream
                    roles = [m["role"] for m in fake_sb.tables["chat_messages"] if m["session_id"] == sess_id]
                    assert roles == ["user", "assistant"]

        assert seen_done is True

        # 3. Simulate page refresh: GET /chat/sessions and GET /chat/sessions/{id}/messages
        main._SESSION_CONTEXT_CACHE.clear()
        list_res = client.get("/chat/sessions")
        assert list_res.status_code == 200
        sessions = list_res.json()["sessions"]
        assert any(s["id"] == sess_id and s["title"] == "Hello test chat" for s in sessions)

        msgs_res = client.get(f"/chat/sessions/{sess_id}/messages")
        assert msgs_res.status_code == 200
        msgs = msgs_res.json()["messages"]
        assert len(msgs) == 2
        assert msgs[0]["role"] == "user"
        assert msgs[0]["content"] == "Hello test chat"
        assert msgs[1]["role"] == "assistant"
        assert "saved reliably" in msgs[1]["content"]
        assert isinstance(msgs[1].get("sources"), list) and len(msgs[1]["sources"]) == 1
        assert msgs[1]["sources"][0]["url"] == "https://karpathy.ai/"
    finally:
        main.app.dependency_overrides.clear()


def test_access_jwt_stays_short_lived_and_refresh_endpoint_rotates_tokens(monkeypatch):
    from fastapi import HTTPException
    from app import auth
    from app.config import Config

    assert Config.JWT_EXPIRY_MINUTES == 60

    fake_sb = _FakeSupabase()
    fake_sb.tables["users"] = [{"id": "usr_test_1", "email": "ajay@example.com", "is_verified": True}]
    monkeypatch.setattr(auth, "supabase", fake_sb)
    monkeypatch.setattr(main, "supabase", fake_sb)

    # Verify refresh token cannot be used as an access Bearer token
    monkeypatch.setattr(
        auth.jwt,
        "decode",
        lambda tok, *_a, **_kw: (
            {"sub": "usr_test_1", "email": "ajay@example.com", "type": "refresh", "jti": "j1"}
            if "refresh" in tok
            else {"sub": "usr_test_1", "email": "ajay@example.com", "type": "access"}
        ),
    )

    from fastapi.security import HTTPAuthorizationCredentials
    import pytest

    with pytest.raises(HTTPException) as exc_info:
        auth.verify_token(HTTPAuthorizationCredentials(scheme="Bearer", credentials="refresh-tok-1"))
    assert exc_info.value.status_code == 401

    seq = {"n": 0}

    def fake_encode(payload, *_a, **_kw):
        seq["n"] += 1
        return f"tok-{payload.get('type')}-{seq['n']}"

    monkeypatch.setattr(auth.jwt, "encode", fake_encode)

    client = TestClient(main.app)
    res = client.post("/auth/refresh", json={"refresh_token": "refresh-tok-1"})
    assert res.status_code == 200
    body = res.json()
    assert body["access_token"].startswith("tok-access-")
    assert body["refresh_token"].startswith("tok-refresh-")
    assert body["refresh_token"] != "refresh-tok-1"


def test_get_messages_surfaces_500_on_db_error_instead_of_empty_200(monkeypatch):
    class _BrokenSupabase:
        def table(self, name):
            class _Q:
                def select(self, *_a): return self
                def eq(self, *_a): return self
                def execute(self):
                    if name == "chat_sessions":
                        return types.SimpleNamespace(data=[{"id": "s1", "user_id": "usr_test_1"}])
                    raise RuntimeError("Supabase read timeout")
            return _Q()

    monkeypatch.setattr(main, "supabase", _BrokenSupabase())
    main.app.dependency_overrides[get_current_user] = lambda: {"user_id": "usr_test_1", "email": "a@b.com"}
    try:
        client = TestClient(main.app)
        res = client.get("/chat/sessions/s1/messages")
        assert res.status_code == 500
    finally:
        main.app.dependency_overrides.clear()


def test_get_messages_include_documents_enforces_ownership_and_sanitizes_errors(monkeypatch):
    fake_sb = _FakeSupabase()
    fake_sb.tables["chat_sessions"].append(
        {"id": "sess_priv", "user_id": "owner_1", "title": "Private Session", "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-01T00:00:00Z"}
    )
    fake_sb.tables["chat_messages"].append(
        {"id": "m1", "session_id": "sess_priv", "role": "user", "content": "Confidential query", "created_at": "2026-01-01T00:00:01Z"}
    )
    fake_sb.tables["user_documents"].append(
        {"id": "doc_priv", "user_id": "owner_1", "filename": "secret_plan.pdf"}
    )
    fake_sb.tables["session_documents"].append(
        {"session_id": "sess_priv", "document_id": "doc_priv", "user_documents": {"id": "doc_priv", "filename": "secret_plan.pdf"}}
    )
    monkeypatch.setattr(main, "supabase", fake_sb)

    client = TestClient(main.app)
    try:
        # 1. Attacker cannot access messages OR documents via include_documents=true
        main.app.dependency_overrides[get_current_user] = lambda: {"user_id": "attacker_2", "email": "att@example.com"}
        bad_res = client.get("/chat/sessions/sess_priv/messages?include_documents=true")
        assert bad_res.status_code == 404
        assert "Confidential query" not in bad_res.text
        assert "secret_plan.pdf" not in bad_res.text

        # 2. Owner receives both messages and linked documents in a single round-trip
        main.app.dependency_overrides[get_current_user] = lambda: {"user_id": "owner_1", "email": "own@example.com"}
        ok_res = client.get("/chat/sessions/sess_priv/messages?include_documents=true")
        assert ok_res.status_code == 200
        body = ok_res.json()
        assert len(body["messages"]) == 1
        assert body["messages"][0]["content"] == "Confidential query"
        assert body["documents"] == [{"id": "doc_priv", "filename": "secret_plan.pdf"}]
    finally:
        main.app.dependency_overrides.clear()


def test_groq_service_titling_cooldown_and_streaming_session_retitle(monkeypatch):
    import httpx
    from app.config import Config
    from app.services.groq_service import GroqService, groq_service

    svc = GroqService(ttl_seconds=3600)
    monkeypatch.setattr(Config, "GROQ_API_KEY", "gsk_fake_groq_test_key")

    class _FakeGroqClient:
        def __init__(self):
            self.posted_models = []

        def get(self, url, headers=None, timeout=5.0):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "whisper-large-v3", "active": True},
                        {"id": "openai/gpt-oss-20b", "active": True},
                        {"id": "llama-3.1-8b-instant", "active": True},
                    ]
                },
            )

        def post(self, url, headers=None, json=None, timeout=6.0):
            m = json["model"]
            self.posted_models.append(m)
            if m == "openai/gpt-oss-20b":
                return httpx.Response(
                    429,
                    json={"error": {"message": "Rate limit reached. Please try again in 15.5s."}},
                )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": "<think>short chain</think>\nTitle: \"Uber AI Coding Caps.\""
                            }
                        }
                    ]
                },
            )

    fake_client = _FakeGroqClient()
    monkeypatch.setattr(svc, "_get_client", lambda: fake_client)

    title = svc.generate_chat_title(
        question="What numbers did Uber's leadership disclose about AI coding adoption, token spending, and monthly caps?",
        answer="Uber disclosed 95% monthly adoption and a $1,500 monthly cap.",
    )
    assert title == "Uber AI Coding Caps"
    assert "openai/gpt-oss-20b" in fake_client.posted_models
    assert "llama-3.1-8b-instant" in fake_client.posted_models
    assert svc._is_cooled_down("openai/gpt-oss-20b") is True

    # End-to-end SSE test: auto-titles truncated session prefix and returns session_title in done event,
    # while preserving an explicit manual rename.
    fake_sb = _FakeSupabase()
    monkeypatch.setattr(main, "supabase", fake_sb)
    main._SESSION_CONTEXT_CACHE.clear()
    main.app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "usr_test_1",
        "email": "ajay@example.com",
    }

    async def fake_stream(**_kwargs):
        yield {"type": "metadata", "search_type_used": "PDF Document", "sources": [], "routing_metadata": {}}
        yield {"type": "token", "chunk": "Uber set a $1,500 monthly cap per engineer."}
        yield {
            "type": "done",
            "full_answer": "Uber set a $1,500 monthly cap per engineer.",
            "sources": [],
            "search_type_used": "PDF Document",
            "routing_metadata": {},
        }

    monkeypatch.setattr(main, "hybrid_search_stream", fake_stream)
    monkeypatch.setattr(main, "_finalize_memory_turn_background", lambda *a, **kw: None)
    monkeypatch.setattr(groq_service, "generate_chat_title", lambda **_kw: "Uber AI Coding Caps")

    try:
        client = TestClient(main.app)
        create_res = client.post("/chat/sessions", json={"title": "What numbers did Uber's leadersh..."})
        sess_id = create_res.json()["session"]["id"]

        done_events = []
        with client.stream(
            "POST",
            f"/chat/sessions/{sess_id}/messages/stream",
            json={
                "question": "What numbers did Uber's leadership disclose about AI coding adoption, token spending, and monthly caps?",
                "search_type": "hybrid",
                "incognito": False,
            },
        ) as resp:
            assert resp.status_code == 200
            for raw_line in resp.iter_lines():
                if raw_line and raw_line.startswith("data:"):
                    ev = json.loads(raw_line[5:].strip())
                    if ev["type"] == "done":
                        done_events.append(ev)

        assert len(done_events) == 1
        assert done_events[0].get("session_title") == "Uber AI Coding Caps"
        assert fake_sb.tables["chat_sessions"][0]["title"] == "Uber AI Coding Caps"

        # Manual rename is never overwritten on subsequent turns
        client.put(f"/chat/sessions/{sess_id}?title=My%20Custom%20Board%20Notes")
        done_events.clear()
        with client.stream(
            "POST",
            f"/chat/sessions/{sess_id}/messages/stream",
            json={"question": "What did Microsoft do?", "search_type": "hybrid", "incognito": False},
        ) as resp:
            for raw_line in resp.iter_lines():
                if raw_line and raw_line.startswith("data:"):
                    ev = json.loads(raw_line[5:].strip())
                    if ev["type"] == "done":
                        done_events.append(ev)
        assert fake_sb.tables["chat_sessions"][0]["title"] == "My Custom Board Notes"
    finally:
        main.app.dependency_overrides.clear()

