from __future__ import annotations
from typing import Optional, List, Dict, Any
from fastapi import BackgroundTasks, FastAPI, Request, UploadFile, File, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from .rag.hybrid import hybrid_search, hybrid_search_stream
import asyncio
from datetime import datetime, timezone
import json
import os
import re
import shutil
import threading
import time
from .vector_store import (
    GeminiOCRError,
    SUPPORTED_DOCUMENT_EXTENSIONS,
    process_and_store_pdf,
    invalidate_cached_document_text,
)
from supabase import create_client, Client
import bcrypt
from .config import Config, sanitize_error_message
from .models.schemas import (
    SignUpRequest, SignUpResponse, 
    SignInRequest, SignInResponse, GoogleSignInRequest,
    VerifyOTPRequest, VerifyOTPResponse,
    ResendOTPRequest,
    RefreshTokenRequest, RefreshTokenResponse,
    QueryRequest, QueryResponse,  
    UploadResponse, CreateSessionRequest,
    CreateArtifactRequest,
    DiaryUpdateRequest, MemorySearchRequest, BranchSwitchRequest,
)
from .auth import (
    create_access_token, create_refresh_token, get_current_user, supabase,
    generate_otp, send_otp_email, store_otp, verify_otp, verify_refresh_token,
    check_signin_rate_limit, record_signin_failure, clear_signin_failures, revoke_refresh_token,
    verify_google_id_token,
)
from .services.model_service import model_service
from .services.groq_service import groq_service
from .services.library_service import (
    create_artifact as create_library_artifact,
    delete_artifact as delete_library_artifact,
    detect_requested_artifact_format,
    erase_user_library_storage,
    get_user_file_path,
    list_artifacts as list_library_artifacts,
    list_user_files_enriched,
    remove_persisted_user_file,
    resolve_artifact_download,
    resolve_user_file_download,
)

# Email validation regex (RFC 5322 simplified)
EMAIL_REGEX = re.compile(
    r'^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$'
)

def validate_email_format(email: str) -> bool:
    """Check email format and that domain has a valid TLD."""
    if not EMAIL_REGEX.match(email):
        return False
    domain = email.split("@")[1].lower()
    parts = domain.split(".")
    if len(parts) < 2 or len(parts[-1]) < 2 or ".." in domain:
        return False
    return True

app = FastAPI(title="DualMind API", version="1.0.0")

# Configure CORS properly
app.add_middleware(
    CORSMiddleware,
    allow_origins=Config.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["*"],
)

# Ensure upload directory exists
os.makedirs(Config.UPLOAD_DIR, exist_ok=True)

@app.on_event("startup")
def _warmup_model_catalog():
    if os.getenv("DISABLE_MODEL_WARMUP", "false").lower() == "true":
        return

    def _warm_router_and_models():
        try:
            from .routing.stage1_semantic import get_stage1_router
            get_stage1_router()._init_if_needed()
        except Exception:
            pass
        if Config.get_gemini_key():
            try:
                model_service.get_models(force_refresh=True)
            except Exception:
                pass

    def _warm_embeddings():
        try:
            from .vector_store import _get_embedding_model
            _get_embedding_model()
        except Exception:
            pass

    threading.Thread(target=_warm_router_and_models, daemon=True).start()
    threading.Thread(target=_warm_embeddings, daemon=True).start()


# ========== HEALTH CHECK & METADATA ==========
@app.get("/")
def root():
    return {"message": "DualMind API is running", "status": "healthy"}

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "version": "3.0.0-4tier-router",
        "provider": Config.LLM_PROVIDER,
        "default_model": Config.LLM_MODEL,
        "gemini_configured": bool(Config.get_gemini_key()),
    }

@app.get("/models")
def get_available_models(refresh: int = 0):
    """Returns dynamic list of models available with the configured API key."""
    return model_service.get_models(force_refresh=bool(refresh))

# ========== AUTH ENDPOINTS ==========

def _require_self_signup_enabled() -> None:
    """Gate self-service registration (disabled by default until OIDC SSO is wired)."""
    if not Config.ALLOW_SELF_SIGNUP:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account self-registration is temporarily disabled. Please sign in or contact your workspace administrator.",
        )


@app.post("/auth/signup")
async def signup(request: SignUpRequest):
    """
    Step 1: Register user and send OTP email.
    Only for NEW users. Existing users get an error.
    """
    _require_self_signup_enabled()
    if not validate_email_format(request.email):
        raise HTTPException(
            status_code=400,
            detail="Invalid email address. Please enter a valid email (e.g. name@example.com)."
        )

    if len(request.password) < 6:
        raise HTTPException(
            status_code=400,
            detail="Password must be at least 6 characters."
        )

    existing = supabase.table("users").select("*").eq("email", request.email).execute()
    if existing.data:
        raise HTTPException(
            status_code=400, 
            detail="User already exists. Please sign in instead."
        )

    pending = supabase.table("pending_users").select("*").eq("email", request.email).execute()
    if pending.data:
        supabase.table("pending_users").delete().eq("email", request.email).execute()

    hashed_password = bcrypt.hashpw(request.password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')

    try:
        supabase.table("pending_users").insert({
            "email": request.email,
            "hashed_password": hashed_password,
            "full_name": request.full_name,
            "created_at": "now()"
        }).execute()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Signup failed: {str(e)}")

    otp = generate_otp()
    store_otp(request.email, otp)
    email_sent = send_otp_email(request.email, otp)

    if not email_sent:
        supabase.table("pending_users").delete().eq("email", request.email).execute()
        raise HTTPException(
            status_code=500,
            detail="Failed to send verification email. Please try again."
        )

    return {
        "message": "Verification code sent to your email",
        "email": request.email,
        "requires_otp": True
    }

@app.post("/auth/verify-otp")
async def verify_otp_endpoint(request: VerifyOTPRequest):
    """
    Step 2: Verify OTP and create user account.
    Only for pending users. Returns access_token on success.
    """
    _require_self_signup_enabled()
    existing = supabase.table("users").select("*").eq("email", request.email).execute()
    if existing.data:
        return VerifyOTPResponse(
            message="Email already verified. Please login.",
            already_verified=True,
            verified=True
        )

    if not verify_otp(request.email, request.otp):
        raise HTTPException(
            status_code=400,
            detail="Invalid or expired OTP. Please request a new one."
        )

    pending = supabase.table("pending_users").select("*").eq("email", request.email).execute()
    if not pending.data:
        raise HTTPException(
            status_code=400,
            detail="No pending registration found. Please sign up again."
        )

    user_data = pending.data[0]

    try:
        response = supabase.table("users").insert({
            "email": user_data["email"],
            "hashed_password": user_data["hashed_password"],
            "full_name": user_data["full_name"],
            "is_verified": True,
            "created_at": "now()"
        }).execute()
        
        user = response.data[0]
        supabase.table("pending_users").delete().eq("email", request.email).execute()
        access_token = create_access_token(data={"sub": user["id"], "email": user["email"]})
        refresh_token = create_refresh_token(data={"sub": user["id"], "email": user["email"]})
        
        return VerifyOTPResponse(
            message="Account verified and created successfully",
            access_token=access_token,
            refresh_token=refresh_token,
            user_id=user["id"],
            email=user["email"],
            verified=True,
            already_verified=False
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Account creation failed: {str(e)}")

@app.post("/auth/resend-otp")
async def resend_otp(request: ResendOTPRequest):
    """Resend OTP for existing pending user"""
    _require_self_signup_enabled()
    existing = supabase.table("users").select("*").eq("email", request.email).execute()
    if existing.data:
        raise HTTPException(
            status_code=400,
            detail="Email already verified. Please login."
        )

    pending = supabase.table("pending_users").select("*").eq("email", request.email).execute()
    if not pending.data:
        raise HTTPException(
            status_code=400,
            detail="No pending registration found. Please sign up again."
        )

    otp = generate_otp()
    store_otp(request.email, otp)
    email_sent = send_otp_email(request.email, otp)

    if not email_sent:
        raise HTTPException(
            status_code=500,
            detail="Failed to send verification email. Please try again."
        )

    return {
        "message": "New verification code sent to your email",
        "email": request.email
    }

@app.post("/auth/signin")
@app.post("/auth/signin")
async def signin(request: SignInRequest, http_request: Request):
    """
    Sign in existing user.
    Returns error if user doesn't exist or password is wrong.
    """
    client_host = http_request.client.host if http_request.client else "unknown"
    rate_key = f"{request.email.strip().lower()}:{client_host}"
    check_signin_rate_limit(rate_key)
    response = supabase.table("users").select("*").eq("email", request.email).execute()
    if not response.data:
        record_signin_failure(rate_key)
        raise HTTPException(
            status_code=401, 
            detail="Account not found. Please sign up first."
        )
    
    user = response.data[0]
    
    if not bcrypt.checkpw(request.password.encode('utf-8'), user["hashed_password"].encode('utf-8')):
        record_signin_failure(rate_key)
        raise HTTPException(
            status_code=401, 
            detail="Invalid password. Please try again."
        )
    
    clear_signin_failures(rate_key)
    access_token = create_access_token(data={"sub": user["id"], "email": user["email"]})
    refresh_token = create_refresh_token(data={"sub": user["id"], "email": user["email"]})
    
    return SignInResponse(
        message="Login successful",
        access_token=access_token,
        refresh_token=refresh_token,
        user_id=user["id"],
        email=user["email"]
    )

@app.get("/auth/google/config")
async def get_google_auth_config():
    """Return public OIDC Client ID when Google Sign-In is configured on the server."""
    client_id = Config.get_google_client_id()
    return {
        "enabled": bool(client_id),
        "client_id": client_id or None,
    }


@app.post("/auth/google", response_model=SignInResponse)
async def google_signin(request: GoogleSignInRequest, http_request: Request):
    """
    Sign in an existing DualMind user using a Google OIDC ID token.
    Strictly sign-in only: unknown emails are rejected with 403 (no auto-signup).
    """
    client_host = http_request.client.host if http_request.client else "unknown"
    ip_rate_key = f"google:{client_host}"
    check_signin_rate_limit(ip_rate_key)

    try:
        verified = verify_google_id_token(request.id_token)
    except HTTPException:
        record_signin_failure(ip_rate_key)
        raise

    verified_email = verified["email"]
    rate_key = f"google:{verified_email}:{client_host}"
    check_signin_rate_limit(rate_key)

    # Read-only lookup in existing users table (supports case-insensitive Supabase matches + mocks)
    users_query = supabase.table("users").select("id,email,is_verified")
    if hasattr(users_query, "ilike"):
        response = users_query.ilike("email", verified_email).execute()
    else:
        response = users_query.eq("email", verified_email).execute()

    matched_user = None
    for row in (response.data or []):
        if str(row.get("email") or "").strip().lower() == verified_email:
            matched_user = row
            break

    if not matched_user:
        record_signin_failure(rate_key)
        record_signin_failure(ip_rate_key)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This Google account is not registered in DualMind. Sign-up is disabled.",
        )

    if matched_user.get("is_verified") is False:
        record_signin_failure(rate_key)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is not verified. Please contact support.",
        )

    clear_signin_failures(rate_key)
    clear_signin_failures(ip_rate_key)
    payload = {"sub": matched_user["id"], "email": matched_user["email"]}
    return SignInResponse(
        message="Login successful",
        access_token=create_access_token(data=payload),
        refresh_token=create_refresh_token(data=payload),
        user_id=matched_user["id"],
        email=matched_user["email"],
    )


@app.post("/auth/refresh", response_model=RefreshTokenResponse)
async def refresh_session_token(request: RefreshTokenRequest):
    """Exchange a valid refresh token for a fresh short-lived access token and rotated refresh token."""
    user_info = verify_refresh_token(request.refresh_token, consume=True)
    payload = {"sub": user_info["user_id"], "email": user_info["email"]}
    return RefreshTokenResponse(
        access_token=create_access_token(data=payload),
        refresh_token=create_refresh_token(data=payload),
        user_id=user_info["user_id"],
        email=user_info["email"],
    )


@app.post("/auth/logout")
async def logout_session(request: Optional[RefreshTokenRequest] = None):
    """Revoke refresh token on sign-out."""
    if request and request.refresh_token:
        revoke_refresh_token(request.refresh_token)
    return {"message": "Logged out"}

@app.get("/auth/me")
async def get_me(current_user: dict = Depends(get_current_user)):
    return {"user_id": current_user["user_id"], "email": current_user["email"]}

# ========== CHAT SESSION ENDPOINTS ==========

@app.get("/chat/sessions")
async def get_sessions(
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user),
):
    uid = current_user["user_id"]

    def _load_sessions_sync() -> tuple:
        response = (
            supabase.table("chat_sessions")
            .select("id,user_id,title,created_at,updated_at")
            .eq("user_id", uid)
            .order("updated_at", desc=True)
            .execute()
        )
        sessions = response.data or []

        untitled_ids = [
            s["id"]
            for s in sessions
            if (s.get("title") or "").strip() in ("New Chat", "New chat", "New conversation", "Untitled", "")
        ]
        msg_by_session: Dict[str, List[Dict[str, Any]]] = {}
        if untitled_ids:
            try:
                msg_rows = (
                    supabase.table("chat_messages")
                    .select("session_id,role,content,created_at")
                    .in_("session_id", untitled_ids)
                    .order("created_at", desc=False)
                    .execute()
                )
                for row in msg_rows.data or []:
                    msg_by_session.setdefault(row["session_id"], []).append(row)
            except Exception:
                pass

        cleaned_sessions = []
        to_delete: List[str] = []
        to_retitle: List[tuple] = []
        now_utc = datetime.now(timezone.utc)
        for s in sessions:
            title = (s.get("title") or "").strip()
            if title in ("New Chat", "New chat", "New conversation", "Untitled", ""):
                try:
                    sess_msgs = msg_by_session.get(s["id"], [])
                    if not sess_msgs:
                        age_seconds = 9999.0
                        ts_raw = s.get("updated_at") or s.get("created_at")
                        if isinstance(ts_raw, str) and ts_raw:
                            try:
                                parsed_ts = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
                                if parsed_ts.tzinfo is None:
                                    parsed_ts = parsed_ts.replace(tzinfo=timezone.utc)
                                age_seconds = (now_utc - parsed_ts).total_seconds()
                            except Exception:
                                pass
                        if age_seconds > 600.0:
                            to_delete.append(s["id"])
                            continue
                    else:
                        first_user = next((m for m in sess_msgs if m.get("role") == "user" and m.get("content")), None)
                        if first_user:
                            recovered_title = first_user["content"].strip()
                            if len(recovered_title) > 35:
                                recovered_title = recovered_title[:35].rstrip() + "..."
                            s["title"] = recovered_title
                            to_retitle.append((s["id"], recovered_title))
                except Exception:
                    pass
            cleaned_sessions.append(s)
        return cleaned_sessions, to_delete, to_retitle

    def _cleanup_untitled_bg(delete_ids: List[str], retitle_pairs: List[tuple]) -> None:
        for sid in delete_ids:
            try:
                supabase.table("chat_sessions").delete().eq("id", sid).eq("user_id", uid).execute()
            except Exception:
                pass
        for sid, new_t in retitle_pairs:
            try:
                supabase.table("chat_sessions").update({"title": new_t}).eq("id", sid).eq("user_id", uid).execute()
            except Exception:
                pass

    try:
        cleaned_sessions, to_delete, to_retitle = await asyncio.to_thread(_load_sessions_sync)
        if to_delete or to_retitle:
            background_tasks.add_task(_cleanup_untitled_bg, to_delete, to_retitle)
        return {"sessions": cleaned_sessions}
    except Exception as e:
        raise HTTPException(500, f"Failed to get sessions: {sanitize_error_message(e)}")

_SESSION_CONTEXT_CACHE: Dict[str, Dict[str, Any]] = {}
_SESSION_CACHE_LOCK = threading.Lock()
_SESSION_CACHE_TTL_SECONDS = 600.0


def _get_cached_session_context(session_id: str, user_id: str) -> Optional[tuple]:
    with _SESSION_CACHE_LOCK:
        entry = _SESSION_CONTEXT_CACHE.get(session_id)
        if not entry or entry.get("user_id") != str(user_id):
            return None
        if (time.time() - entry.get("ts", 0.0)) > _SESSION_CACHE_TTL_SECONDS:
            _SESSION_CONTEXT_CACHE.pop(session_id, None)
            return None
        msgs = list(entry.get("messages") or [])[-10:]
        conv_ctx = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in msgs)
        return entry["session"], conv_ctx, list(entry.get("docs") or [])


def _set_cached_session_context(
    session_id: str,
    user_id: str,
    session_obj: Any,
    messages: List[Dict[str, Any]],
    docs: List[str],
) -> None:
    with _SESSION_CACHE_LOCK:
        _SESSION_CONTEXT_CACHE[session_id] = {
            "user_id": str(user_id),
            "session": session_obj,
            "messages": list(messages)[-10:],
            "docs": list(docs),
            "ts": time.time(),
        }


def _append_cached_session_turns(
    session_id: str,
    user_text: str,
    assistant_text: str,
    new_title: Optional[str] = None,
) -> None:
    with _SESSION_CACHE_LOCK:
        entry = _SESSION_CONTEXT_CACHE.get(session_id)
        if not entry:
            return
        msgs = list(entry.get("messages") or [])
        msgs.append({"role": "user", "content": user_text})
        if assistant_text:
            msgs.append({"role": "assistant", "content": assistant_text})
        entry["messages"] = msgs[-10:]
        if new_title and entry["session"].data:
            entry["session"].data[0]["title"] = new_title
        entry["ts"] = time.time()


@app.post("/chat/sessions")
async def create_session(request: Optional[CreateSessionRequest] = None, current_user: dict = Depends(get_current_user)):
    try:
        session_title = (request.title.strip() if request and request.title else "") or "New Chat"
        response = supabase.table("chat_sessions").insert({
            "user_id": current_user["user_id"],
            "title": session_title,
            "created_at": "now()",
            "updated_at": "now()"
        }).execute()
        created = response.data[0]
        _set_cached_session_context(created["id"], current_user["user_id"], response, [], [])
        return {"session": created}
    except Exception as e:
        raise HTTPException(500, f"Failed to create session: {str(e)}")

@app.put("/chat/sessions/{session_id}")
async def rename_session(session_id: str, title: str, current_user: dict = Depends(get_current_user)):
    try:
        supabase.table("chat_sessions")\
            .update({"title": title, "updated_at": "now()"})\
            .eq("id", session_id)\
            .eq("user_id", current_user["user_id"])\
            .execute()
        with _SESSION_CACHE_LOCK:
            entry = _SESSION_CONTEXT_CACHE.get(session_id)
            if entry and entry.get("user_id") == str(current_user["user_id"]) and entry["session"].data:
                entry["session"].data[0]["title"] = title
        return {"message": "Session renamed"}
    except Exception as e:
        raise HTTPException(500, f"Failed to rename session: {str(e)}")

def _assert_session_owner(session_id: str, user_id: str) -> None:
    session = (
        supabase.table("chat_sessions")
        .select("id")
        .eq("id", session_id)
        .eq("user_id", user_id)
        .limit(1)
        .execute()
    )
    if not session.data:
        raise HTTPException(404, "Session not found")


@app.delete("/chat/sessions/{session_id}")
async def delete_session(session_id: str, current_user: dict = Depends(get_current_user)):
    try:
        _assert_session_owner(session_id, current_user["user_id"])
        supabase.table("chat_messages").delete().eq("session_id", session_id).execute()
        supabase.table("chat_sessions").delete().eq("id", session_id).eq("user_id", current_user["user_id"]).execute()
        with _SESSION_CACHE_LOCK:
            _SESSION_CONTEXT_CACHE.pop(session_id, None)
        return {"message": "Session deleted"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Failed to delete session: {sanitize_error_message(e)}")

@app.get("/chat/sessions/{session_id}/messages")
async def get_messages(
    session_id: str,
    include_documents: bool = False,
    current_user: dict = Depends(get_current_user),
):
    uid = current_user["user_id"]

    def _fetch_messages_sync() -> tuple:
        def _exec_with_retry(fn):
            try:
                return fn()
            except Exception as first_err:
                low_e = str(first_err).lower()
                if any(k in low_e for k in ("protocol", "eof", "reset", "closed", "timeout", "broken pipe", "stream")):
                    time.sleep(0.08)
                    return fn()
                raise

        session_res = _exec_with_retry(
            lambda: supabase.table("chat_sessions")
            .select("id,user_id,title")
            .eq("id", session_id)
            .eq("user_id", uid)
            .execute()
        )
        # Strictly enforce ownership BEFORE reading or returning messages/docs
        if not session_res.data:
            return None, [], []

        try:
            msg_res = _exec_with_retry(
                lambda: supabase.table("chat_messages")
                .select("id,session_id,role,content,sources,metadata,created_at")
                .eq("session_id", session_id)
                .execute()
            )
        except Exception as msg_err:
            if "metadata" in str(msg_err).lower() or "42703" in str(msg_err):
                msg_res = _exec_with_retry(
                    lambda: supabase.table("chat_messages")
                    .select("id,session_id,role,content,sources,created_at")
                    .eq("session_id", session_id)
                    .execute()
                )
            else:
                raise

        docs_list: List[Dict[str, Any]] = []
        if include_documents:
            try:
                doc_resp = _exec_with_retry(
                    lambda: supabase.table("session_documents")
                    .select("document_id, user_documents(filename, id)")
                    .eq("session_id", session_id)
                    .execute()
                )
                for item in doc_resp.data or []:
                    if item.get("user_documents"):
                        docs_list.append({
                            "id": item["user_documents"]["id"],
                            "filename": item["user_documents"]["filename"],
                        })
            except Exception:
                docs_list = []

        msgs = msg_res.data if msg_res.data else []
        msgs.sort(key=lambda x: x.get("created_at", ""))
        return session_res.data[0], msgs, docs_list

    try:
        owner_row, messages, docs = await asyncio.to_thread(_fetch_messages_sync)
        if owner_row is None:
            raise HTTPException(404, "Session not found")
        payload: Dict[str, Any] = {"messages": messages}
        if include_documents:
            payload["documents"] = docs
        return payload
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in get_messages: {sanitize_error_message(e)}")
        raise HTTPException(500, f"Failed to load messages: {sanitize_error_message(e)}")


def _prepare_session_context(session_id: str, user_id: str) -> tuple:
    """Validate session ownership, load recent conversation turns, and list session docs (RAM-cached)."""
    cached = _get_cached_session_context(session_id, user_id)
    if cached is not None:
        return cached

    def _fetch_turn_context_sync():
        sess_res = (
            supabase.table("chat_sessions")
            .select("*")
            .eq("id", session_id)
            .eq("user_id", user_id)
            .execute()
        )
        if not sess_res.data:
            return None, None, None
        msgs_res = (
            supabase.table("chat_messages")
            .select("role,content,created_at")
            .eq("session_id", session_id)
            .order("created_at", desc=True)
            .limit(10)
            .execute()
        )
        try:
            d_resp = (
                supabase.table("session_documents")
                .select("user_documents(filename)")
                .eq("session_id", session_id)
                .execute()
            )
        except Exception:
            d_resp = None
        return sess_res, msgs_res, d_resp

    session, previous, docs_resp = _fetch_turn_context_sync()
    if session is None or not session.data:
        raise HTTPException(404, "Session not found")

    prev_list = list(reversed(previous.data)) if (previous and previous.data) else []
    conversation_context = "\n".join(
        f"{msg['role'].upper()}: {msg['content']}" for msg in prev_list
    )

    available_docs: List[str] = []
    for item in (docs_resp.data if docs_resp else None) or []:
        ud = item.get("user_documents")
        if isinstance(ud, dict) and ud.get("filename"):
            available_docs.append(ud["filename"])

    _set_cached_session_context(session_id, user_id, session, prev_list, available_docs)
    return session, conversation_context, available_docs


def _serialize_attachments(query_request: QueryRequest) -> Optional[List[Dict[str, Any]]]:
    if not query_request.attachments:
        return None
    return [att.model_dump() for att in query_request.attachments]


_DEFAULT_SESSION_TITLES = frozenset({
    "new chat", "new conversation", "untitled", "",
})
_GREETING_SESSION_TITLES = frozenset({
    "hi", "hello", "hey", "hii", "greeting", "greetings",
    "quick greeting", "general greeting", "welcome", "casual greeting",
})


def _is_auto_title_eligible(current_title: str, question: str) -> bool:
    cur = (current_title or "").strip()
    low = cur.lower()
    if low in _DEFAULT_SESSION_TITLES:
        return True
    q_clean = (question or "").strip()
    if not q_clean:
        return False
    # Frontend seeds new sessions with first 32 chars (+ "...") of the first message
    if cur == q_clean:
        return True
    if cur.endswith("...") and len(cur) > 6:
        prefix = cur[:-3].strip()
        if prefix and q_clean.startswith(prefix):
            return True
    # Replace generic Turn-1 greeting title once user asks a real substantive question
    if low in _GREETING_SESSION_TITLES and len(q_clean) >= 12:
        return True
    return False


def _update_session_title_if_default(
    session,
    session_id: str,
    question: str,
    answer: str = "",
    conversation_context: Optional[str] = None,
    allow_groq: bool = False,
) -> Optional[str]:
    update_data: Dict[str, Any] = {"updated_at": "now()"}
    cur_title = ""
    if session and getattr(session, "data", None):
        cur_title = (session.data[0].get("title") or "").strip()

    chosen_title: Optional[str] = None
    if allow_groq and groq_service.is_configured() and _is_auto_title_eligible(cur_title, question):
        chosen_title = groq_service.generate_chat_title(
            question=question,
            answer=answer,
            conversation_context=conversation_context,
        )

    if not chosen_title and cur_title in ("New Chat", "New chat", "New conversation", "Untitled", ""):
        derived_title = (question or "").strip()
        if len(derived_title) > 35:
            derived_title = derived_title[:35].rstrip() + "..."
        if derived_title:
            chosen_title = derived_title

    if chosen_title:
        update_data["title"] = chosen_title
        if session and getattr(session, "data", None):
            session.data[0]["title"] = chosen_title

    supabase.table("chat_sessions").update(update_data).eq("id", session_id).execute()
    return chosen_title or (cur_title or None)


def _resolve_tenant_id(current_user: dict) -> str:
    return str(current_user.get("tenant_id") or current_user["user_id"])


def _record_user_turn_in_memory(
    tenant_id: str,
    user_id: str,
    session_id: str,
    question: str,
    *,
    is_incognito: bool = False,
    workspace_id: Optional[str] = None,
    parent_message_id: Optional[str] = None,
):
    """Ensure conversation record exists and append user turn if non-incognito."""
    from .memory.schemas import ContentBlock, MemoryMessage, MessageRole
    from .memory.store import get_memory_store

    store = get_memory_store()
    conv = store.create_or_get_conversation(
        tenant_id=tenant_id,
        user_id=user_id,
        conversation_id=session_id,
        workspace_id=workspace_id,
        is_incognito=is_incognito,
    )
    if is_incognito:
        return store, None
    user_msg = store.append_message(
        MemoryMessage(
            tenant_id=tenant_id,
            conversation_id=conv.conversation_id,
            user_id=user_id,
            parent_message_id=parent_message_id or conv.active_leaf_id,
            role=MessageRole.USER,
            content_blocks=[ContentBlock(type="text", text=question)],
            plain_text=question,
        )
    )
    return store, user_msg


def _finalize_memory_turn_background(
    tenant_id: str,
    user_id: str,
    session_id: str,
    user_msg: Any,
    emitted_tool_dicts: List[Dict[str, Any]],
    assistant_text: str,
    routing_meta: Optional[Dict[str, Any]] = None,
    *,
    question_text: Optional[str] = None,
    is_incognito: bool = False,
    workspace_id: Optional[str] = None,
    parent_message_id: Optional[str] = None,
) -> None:
    """Persist user/tool/assistant messages and run async post-turn embedding/compaction/fact extraction."""
    try:
        from .memory.post_turn import run_post_turn_pipeline
        from .memory.schemas import ContentBlock, MemoryMessage, MessageRole
        from .memory.store import get_memory_store

        store = get_memory_store()
        if user_msg is None and question_text is not None:
            store, user_msg = _record_user_turn_in_memory(
                tenant_id=tenant_id,
                user_id=user_id,
                session_id=session_id,
                question=question_text,
                is_incognito=is_incognito,
                workspace_id=workspace_id,
                parent_message_id=parent_message_id,
            )

        conv = store.get_conversation(tenant_id, user_id, session_id)
        if conv is None or conv.is_incognito:
            return

        new_msgs: List[MemoryMessage] = [user_msg] if user_msg is not None else []
        parent_id = user_msg.message_id if user_msg is not None else conv.active_leaf_id

        for td in emitted_tool_dicts or []:
            tm = MemoryMessage.model_validate(td)
            tm.parent_message_id = parent_id
            saved_tm = store.append_message(tm)
            parent_id = saved_tm.message_id
            new_msgs.append(saved_tm)

        asst_msg = store.append_message(
            MemoryMessage(
                tenant_id=tenant_id,
                conversation_id=session_id,
                user_id=user_id,
                parent_message_id=parent_id,
                role=MessageRole.ASSISTANT,
                content_blocks=[ContentBlock(type="text", text=assistant_text)],
                plain_text=assistant_text,
                routing_meta=routing_meta,
            )
        )
        new_msgs.append(asst_msg)

        run_post_turn_pipeline(
            tenant_id=tenant_id,
            user_id=user_id,
            conversation_id=session_id,
            new_messages=new_msgs,
            store=store,
        )
    except Exception as exc:
        print(f"Post-turn memory pipeline warning: {exc}")


async def _prepare_turn_and_persist_user_msg(
    *,
    session_id: str,
    query_request: QueryRequest,
    current_user: dict,
):
    """Load session context (0ms when cached) and overlap Supabase chat_messages insert."""
    tenant_id = _resolve_tenant_id(current_user)
    session, conversation_context, available_docs = await asyncio.to_thread(
        _prepare_session_context, session_id, current_user["user_id"]
    )

    attached_names: List[str] = []
    if query_request.uploaded_document:
        attached_names.append(query_request.uploaded_document)
    for att in (query_request.attachments or []):
        if att.filename and att.filename not in attached_names:
            attached_names.append(att.filename)
    for fn in attached_names:
        if fn not in available_docs:
            available_docs.append(fn)
    if attached_names:
        with _SESSION_CACHE_LOCK:
            entry = _SESSION_CONTEXT_CACHE.get(session_id)
            if entry and entry.get("user_id") == str(current_user["user_id"]):
                for fn in attached_names:
                    if fn not in entry.get("docs", []):
                        entry.setdefault("docs", []).append(fn)

    user_msg_save_task = None
    if not query_request.incognito:
        user_message: Dict[str, Any] = {
            "session_id": session_id,
            "role": "user",
            "content": query_request.question,
        }
        if attached_names:
            user_message["metadata"] = {
                "filename": attached_names[0],
                "filenames": attached_names,
            }

        def _persist_user_and_touch_session():
            try:
                res = supabase.table("chat_messages").insert(user_message).execute()
            except Exception as ins_err:
                if "metadata" in user_message and ("metadata" in str(ins_err).lower() or "42703" in str(ins_err)):
                    fallback_msg = {k: v for k, v in user_message.items() if k != "metadata"}
                    res = supabase.table("chat_messages").insert(fallback_msg).execute()
                else:
                    raise
            try:
                _update_session_title_if_default(session, session_id, query_request.question)
            except Exception as exc:
                print(f"Warning updating session timestamp/title: {exc}")
            return res

        user_msg_save_task = asyncio.create_task(asyncio.to_thread(_persist_user_and_touch_session))

    return tenant_id, session, conversation_context, available_docs, None, None, user_msg_save_task


@app.post("/chat/sessions/{session_id}/messages")
async def send_message(
    session_id: str,
    query_request: QueryRequest,
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user)
):
    """Send a chat message routed via the 4-tier intent classification pipeline."""
    (
        tenant_id,
        session,
        conversation_context,
        available_docs,
        mem_store,
        user_mem_msg,
        user_msg_save_task,
    ) = await _prepare_turn_and_persist_user_msg(
        session_id=session_id, query_request=query_request, current_user=current_user
    )
    
    result = await hybrid_search(
        question=query_request.question,
        user_id=current_user["user_id"],
        search_type=query_request.search_type,
        conversation_context=conversation_context,
        filename=query_request.uploaded_document,
        model=query_request.model,
        model_pin=query_request.model_pin,
        web_search_force=query_request.web_search,
        deep_research=query_request.deep_research,
        incognito=query_request.incognito,
        attachments=_serialize_attachments(query_request),
        available_documents=available_docs,
        conversation_id=session_id,
        tenant_id=tenant_id,
        workspace_id=query_request.workspace_id,
        memory_store=mem_store,
    )
    
    if not query_request.incognito:
        if user_msg_save_task is not None:
            await user_msg_save_task
        supabase.table("chat_messages").insert({
            "session_id": session_id,
            "role": "assistant",
            "content": result["answer"],
            "sources": result.get("sources")
        }).execute()
        new_title = _update_session_title_if_default(
            session,
            session_id,
            query_request.question,
            answer=result["answer"],
            conversation_context=conversation_context,
            allow_groq=True,
        )
        _append_cached_session_turns(session_id, query_request.question, result["answer"], new_title=new_title)
        background_tasks.add_task(
            _finalize_memory_turn_background,
            tenant_id,
            current_user["user_id"],
            session_id,
            user_mem_msg,
            result.get("emitted_tool_messages") or [],
            result["answer"],
            result.get("routing_metadata"),
            question_text=query_request.question,
            is_incognito=query_request.incognito,
            workspace_id=query_request.workspace_id,
            parent_message_id=query_request.parent_message_id,
        )
    
    return QueryResponse(
        answer=result["answer"],
        sources=result.get("sources"),
        search_type_used=result["search_type_used"],
        resume_analysis=result.get("resume_analysis"),
        routing_metadata=result.get("routing_metadata"),
        session_title=(session.data[0].get("title") if (session and getattr(session, "data", None)) else None),
    )

@app.post("/chat/sessions/{session_id}/messages/stream")
async def send_message_stream(
    session_id: str,
    query_request: QueryRequest,
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user)
):
    """
    Stream a chat response over HTTP Server-Sent Events (SSE).
    Returns text/event-stream chunks formatted as `data: {...}\n\n`.
    Persists user message immediately (unless incognito=true), and assistant message upon completion.
    """
    (
        tenant_id,
        session,
        conversation_context,
        available_docs,
        mem_store,
        user_mem_msg,
        user_msg_save_task,
    ) = await _prepare_turn_and_persist_user_msg(
        session_id=session_id, query_request=query_request, current_user=current_user
    )

    async def event_generator():
        final_answer = ""
        final_sources = []
        final_routing = None
        emitted_tool_dicts: List[Dict[str, Any]] = []
        stream_completed = False
        event_queue: asyncio.Queue = asyncio.Queue()
        _SENTINEL = object()

        async def _produce_events():
            try:
                async for ev in hybrid_search_stream(
                    question=query_request.question,
                    user_id=current_user["user_id"],
                    search_type=query_request.search_type,
                    conversation_context=conversation_context,
                    filename=query_request.uploaded_document,
                    model=query_request.model,
                    model_pin=query_request.model_pin,
                    web_search_force=query_request.web_search,
                    deep_research=query_request.deep_research,
                    incognito=query_request.incognito,
                    attachments=_serialize_attachments(query_request),
                    available_documents=available_docs,
                    conversation_id=session_id,
                    tenant_id=tenant_id,
                    workspace_id=query_request.workspace_id,
                    memory_store=mem_store,
                ):
                    await event_queue.put(("event", ev))
                await event_queue.put(("end", _SENTINEL))
            except Exception as prod_err:
                await event_queue.put(("error", prod_err))

        persisted_turn = False

        def _persist_turn_sync() -> None:
            nonlocal persisted_turn
            if persisted_turn or query_request.incognito:
                return
            persisted_turn = True
            if final_answer and final_answer.strip():
                try:
                    supabase.table("chat_messages").insert({
                        "session_id": session_id,
                        "role": "assistant",
                        "content": final_answer,
                        "sources": final_sources,
                    }).execute()
                except Exception as e:
                    print(f"Error saving assistant streamed message: {e}")

                updated_title: Optional[str] = None
                try:
                    updated_title = _update_session_title_if_default(
                        session,
                        session_id,
                        query_request.question,
                        answer=final_answer,
                        conversation_context=conversation_context,
                        allow_groq=True,
                    )
                except Exception as e:
                    print(f"Error updating session title in stream: {e}")

                new_title = updated_title or (session.data[0].get("title") if (session and session.data) else None)
                _append_cached_session_turns(session_id, query_request.question, final_answer, new_title=new_title)

        producer_task = asyncio.create_task(_produce_events())
        try:
            while True:
                try:
                    kind, payload = await asyncio.wait_for(event_queue.get(), timeout=8.0)
                except asyncio.TimeoutError:
                    # Keep proxy/browser SSE connections alive during long retrieval or model TTFT
                    yield ": keepalive\n\n"
                    continue

                if kind == "end":
                    stream_completed = True
                    break
                if kind == "error":
                    raise payload

                event = payload
                event_type = event.get("type")
                if event_type == "metadata":
                    final_sources = event.get("sources", [])
                    final_routing = event.get("routing_metadata")
                elif event_type == "token":
                    chunk_txt = event.get("chunk", "")
                    final_answer += chunk_txt
                    if len(chunk_txt) > 24:
                        words = re.findall(r"\S+\s*|\s+", chunk_txt)
                        if len(words) > 1:
                            for wi in range(0, len(words), 2):
                                part = "".join(words[wi : wi + 2])
                                if part:
                                    yield f"data: {json.dumps({'type': 'token', 'chunk': part})}\n\n"
                            continue
                elif event_type == "done":
                    if "full_answer" in event and event["full_answer"]:
                        final_answer = event["full_answer"]
                    if "sources" in event:
                        final_sources = event["sources"]
                    if "routing_metadata" in event:
                        final_routing = event["routing_metadata"]
                    emitted_tool_dicts = event.pop("emitted_tool_messages", []) or []

                    # Persist BOTH user and assistant messages BEFORE emitting `done`
                    # so an immediate browser refresh always loads the full saved chat.
                    if not query_request.incognito:
                        if user_msg_save_task is not None:
                            try:
                                await user_msg_save_task
                            except Exception as e:
                                print(f"Error saving user streamed message: {e}")
                        await asyncio.to_thread(_persist_turn_sync)
                        requested_fmt = detect_requested_artifact_format(query_request.question)
                        if requested_fmt and final_answer and final_answer.strip():
                            try:
                                art_title = (
                                    (session.data[0].get("title") if (session and getattr(session, "data", None)) else None)
                                    or query_request.question[:80]
                                    or "DualMind Report"
                                )
                                if str(art_title).strip().lower() in ("new chat", ""):
                                    art_title = query_request.question[:80]
                                created_artifact = await asyncio.to_thread(
                                    create_library_artifact,
                                    current_user["user_id"],
                                    str(art_title),
                                    final_answer,
                                    requested_fmt,
                                    session_id,
                                    final_sources,
                                )
                                event["artifact"] = created_artifact
                            except Exception as art_err:
                                print(f"Auto-artifact generation warning: {art_err}")
                        if session and getattr(session, "data", None):
                            cur_t = session.data[0].get("title")
                            if cur_t:
                                event["session_title"] = cur_t

                yield f"data: {json.dumps(event)}\n\n"

        except Exception as err:
            print(f"Error during streaming event generation: {sanitize_error_message(err)}")
            err_event = {"type": "error", "message": sanitize_error_message(err)}
            yield f"data: {json.dumps(err_event)}\n\n"
        finally:
            if not producer_task.done():
                producer_task.cancel()
                try:
                    await producer_task
                except BaseException:
                    pass

            if not query_request.incognito:
                if user_msg_save_task is not None and not user_msg_save_task.done():
                    # Detach persistence if request task is being cancelled on client refresh
                    try:
                        await asyncio.shield(user_msg_save_task)
                    except BaseException as e:
                        print(f"Warning finishing user streamed message: {e}")

                if not persisted_turn and final_answer and final_answer.strip():
                    threading.Thread(target=_persist_turn_sync, daemon=True).start()

                if stream_completed and final_answer and final_answer.strip():
                    background_tasks.add_task(
                        _finalize_memory_turn_background,
                        tenant_id,
                        current_user["user_id"],
                        session_id,
                        user_mem_msg,
                        emitted_tool_dicts,
                        final_answer,
                        final_routing,
                        question_text=query_request.question,
                        is_incognito=query_request.incognito,
                        workspace_id=query_request.workspace_id,
                        parent_message_id=query_request.parent_message_id,
                    )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )

@app.post("/chat/sessions/{session_id}/attach")
async def attach_document(session_id: str, filename: str, current_user: dict = Depends(get_current_user)):
    try:
        _assert_session_owner(session_id, current_user["user_id"])
        doc = supabase.table("user_documents")\
            .select("id")\
            .eq("user_id", current_user["user_id"])\
            .eq("filename", filename)\
            .execute()
        if not doc.data:
            raise HTTPException(404, "Document not found")
        
        supabase.table("session_documents").insert({
            "session_id": session_id,
            "document_id": doc.data[0]["id"]
        }).execute()
        with _SESSION_CACHE_LOCK:
            entry = _SESSION_CONTEXT_CACHE.get(session_id)
            if entry and filename not in entry.get("docs", []):
                entry.setdefault("docs", []).append(filename)
        return {"message": f"Document {filename} attached"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Failed to attach document: {str(e)}")

@app.get("/chat/sessions/{session_id}/documents")
async def get_session_documents(session_id: str, current_user: dict = Depends(get_current_user)):
    uid = current_user["user_id"]

    def _fetch_docs_sync() -> Optional[List[Dict[str, Any]]]:
        from concurrent.futures import ThreadPoolExecutor

        def _check_owner():
            return (
                supabase.table("chat_sessions")
                .select("id")
                .eq("id", session_id)
                .eq("user_id", uid)
                .execute()
            )

        def _fetch_docs():
            return (
                supabase.table("session_documents")
                .select("document_id, user_documents(filename, id)")
                .eq("session_id", session_id)
                .execute()
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_owner = pool.submit(_check_owner)
            f_docs = pool.submit(_fetch_docs)
            if not f_owner.result().data:
                return None
            response = f_docs.result()
            documents = []
            for item in response.data or []:
                if item.get("user_documents"):
                    documents.append({
                        "id": item["user_documents"]["id"],
                        "filename": item["user_documents"]["filename"],
                    })
            return documents

    try:
        documents = await asyncio.to_thread(_fetch_docs_sync)
        if documents is None:
            raise HTTPException(404, "Session not found")
        return {"documents": documents}
    except HTTPException:
        raise
    except Exception as e:
        return {"documents": [], "error": sanitize_error_message(e)}

# ========== DOCUMENT ENDPOINTS ==========

def _background_ingest_and_enrich_graph(user_id: str, filename: str) -> None:
    """Run Neo4j GraphRAG ingestion + ontology-guided triple extraction asynchronously after /upload."""
    try:
        from .rag.neo4j_graph import ingest_document_graph, is_neo4j_available
        from .rag.ontology_extractor import enrich_document_ontology_graph

        if not is_neo4j_available():
            return

        resp = (
            supabase.table("document_chunks")
            .select("chunk_text,chunk_index")
            .eq("user_id", user_id)
            .eq("filename", filename)
            .order("chunk_index")
            .limit(100)
            .execute()
        )
        rows = resp.data or []
        if not rows:
            return

        ingest_document_graph(
            user_id=user_id,
            filename=filename,
            chunks=[r["chunk_text"] for r in rows if r.get("chunk_text")],
        )
        if Config.ONTOLOGY_LLM_EXTRACTION:
            enrich_document_ontology_graph(user_id=user_id, filename=filename, chunks=rows[:30])
    except Exception as exc:
        print(f"Background graph ingestion warning: {exc}")


def _background_enrich_ontology(user_id: str, filename: str) -> None:
    """Run ontology-guided LLM triple extraction asynchronously after /upload."""
    try:
        from .rag.neo4j_graph import is_neo4j_available
        from .rag.ontology_extractor import enrich_document_ontology_graph

        if not Config.ONTOLOGY_LLM_EXTRACTION or not is_neo4j_available():
            return

        resp = (
            supabase.table("document_chunks")
            .select("chunk_text,chunk_index")
            .eq("user_id", user_id)
            .eq("filename", filename)
            .order("chunk_index")
            .limit(30)
            .execute()
        )
        rows = resp.data or []
        if rows:
            enrich_document_ontology_graph(user_id=user_id, filename=filename, chunks=rows)
    except Exception as exc:
        print(f"Background ontology enrichment warning: {exc}")


@app.post("/upload")
async def upload_pdf(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    session_id: Optional[str] = None,
    current_user: dict = Depends(get_current_user),
):
    raw_name = os.path.basename(file.filename or "").strip()
    safe_filename = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", raw_name)
    ext = os.path.splitext(safe_filename.lower())[1]
    if not safe_filename or ext not in SUPPORTED_DOCUMENT_EXTENSIONS:
        raise HTTPException(
            400,
            "Unsupported file type. Supported formats: PDF, DOCX, PPTX, XLSX, ODT/ODS/ODP, CSV/TSV, TXT/MD/RTF, JSON/YAML/XML/HTML, EPUB/XPS, and PNG/JPG/WEBP/TIFF images.",
        )

    file_path = str(get_user_file_path(current_user["user_id"], safe_filename))

    max_bytes = 25 * 1024 * 1024
    written = 0
    try:
        with open(file_path, "wb") as buffer:
            while True:
                chunk = file.file.read(65536)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(413, "File exceeds maximum 25 MB upload limit.")
                buffer.write(chunk)
    except HTTPException:
        try:
            os.remove(file_path)
        except OSError:
            pass
        raise

    try:
        chunk_count = await asyncio.to_thread(
            process_and_store_pdf, file_path, current_user["user_id"], safe_filename, False
        )
    except GeminiOCRError as ocr_err:
        try:
            os.remove(file_path)
        except OSError:
            pass
        raise HTTPException(
            status_code=int(getattr(ocr_err, "status_code", 502) or 502),
            detail=sanitize_error_message(str(ocr_err)),
        )
    except Exception:
        try:
            os.remove(file_path)
        except OSError:
            pass
        raise

    if chunk_count <= 0:
        try:
            os.remove(file_path)
        except OSError:
            pass
        raise HTTPException(
            status_code=422,
            detail="Could not extract readable text from this file (it may be empty, binary-only, or corrupted).",
        )

    if session_id:
        def _link_session_doc():
            try:
                sess = (
                    supabase.table("chat_sessions")
                    .select("id")
                    .eq("id", session_id)
                    .eq("user_id", current_user["user_id"])
                    .limit(1)
                    .execute()
                )
                if not sess.data:
                    return
                doc = (
                    supabase.table("user_documents")
                    .select("id")
                    .eq("user_id", current_user["user_id"])
                    .eq("filename", safe_filename)
                    .limit(1)
                    .execute()
                )
                if doc.data:
                    doc_id = doc.data[0]["id"]
                    existing_link = (
                        supabase.table("session_documents")
                        .select("document_id")
                        .eq("session_id", session_id)
                        .eq("document_id", doc_id)
                        .limit(1)
                        .execute()
                    )
                    if not existing_link.data:
                        supabase.table("session_documents").insert({
                            "session_id": session_id,
                            "document_id": doc_id,
                        }).execute()
            except Exception as link_err:
                print(f"Warning linking uploaded document to session: {link_err}")

        await asyncio.to_thread(_link_session_doc)
        with _SESSION_CACHE_LOCK:
            entry = _SESSION_CONTEXT_CACHE.get(session_id)
            if entry and entry.get("user_id") == str(current_user["user_id"]) and safe_filename not in entry.get("docs", []):
                entry.setdefault("docs", []).append(safe_filename)

    background_tasks.add_task(_background_ingest_and_enrich_graph, current_user["user_id"], safe_filename)
    return UploadResponse(
        message="File uploaded and processed successfully",
        filename=safe_filename,
        chunk_count=chunk_count,
    )

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest, current_user: dict = Depends(get_current_user)):
    result = await hybrid_search(
        question=request.question,
        user_id=current_user["user_id"],
        search_type=request.search_type,
        filename=request.uploaded_document,
        model=request.model,
        model_pin=request.model_pin,
        web_search_force=request.web_search,
        deep_research=request.deep_research,
        incognito=request.incognito,
        attachments=_serialize_attachments(request),
    )
    return QueryResponse(
        answer=result["answer"],
        sources=result["sources"],
        search_type_used=result["search_type_used"],
        resume_analysis=result.get("resume_analysis"),
        routing_metadata=result.get("routing_metadata"),
    )

@app.get("/documents")
async def list_documents(current_user: dict = Depends(get_current_user)):
    try:
        response = supabase.table("user_documents").select("*").eq("user_id", current_user["user_id"]).execute()
        return {"documents": response.data}
    except Exception as e:
        return {"documents": [], "error": str(e)}

@app.delete("/documents/{filename}")
async def delete_document(filename: str, current_user: dict = Depends(get_current_user)):
    try:
        supabase.table("document_chunks").delete().eq("user_id", current_user["user_id"]).eq("filename", filename).execute()
        supabase.table("user_documents").delete().eq("user_id", current_user["user_id"]).eq("filename", filename).execute()
        remove_persisted_user_file(current_user["user_id"], filename)
        try:
            from .rag.neo4j_graph import delete_document_graph

            delete_document_graph(user_id=current_user["user_id"], filename=filename)
        except Exception as neo_err:
            print(f"Neo4j graph delete warning: {neo_err}")
        from .cache import get_cache_manager

        invalidate_cached_document_text(current_user["user_id"], filename)
        get_cache_manager().invalidate_user(current_user["user_id"])
        return {"message": f"Document {filename} deleted"}
    except Exception as e:
        raise HTTPException(500, f"Failed to delete: {str(e)}")


@app.get("/library")
async def get_user_library(current_user: dict = Depends(get_current_user)):
    """List the user's uploaded files and DualMind-generated artifacts."""
    files, artifacts = await asyncio.gather(
        asyncio.to_thread(list_user_files_enriched, current_user["user_id"], supabase),
        asyncio.to_thread(list_library_artifacts, current_user["user_id"]),
    )
    return {"files": files, "artifacts": artifacts}


@app.post("/library/artifacts")
async def create_user_artifact(req: CreateArtifactRequest, current_user: dict = Depends(get_current_user)):
    """Generate a PDF or DOCX report artifact from DualMind content."""
    try:
        artifact = await asyncio.to_thread(
            create_library_artifact,
            current_user["user_id"],
            req.title,
            req.content,
            req.format,
            req.session_id,
            req.sources,
        )
        return {"artifact": artifact}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to generate artifact: {sanitize_error_message(exc)}")


@app.get("/library/files/{doc_identifier}/download")
async def download_user_file(doc_identifier: str, current_user: dict = Depends(get_current_user)):
    """Download an uploaded file (or extracted indexed text if original bytes are unavailable)."""
    try:
        disk_path, download_name, media_type, fallback_bytes = await asyncio.to_thread(
            resolve_user_file_download, current_user["user_id"], doc_identifier, supabase
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    if disk_path is not None:
        return FileResponse(
            path=str(disk_path),
            media_type=media_type,
            filename=download_name,
            headers={"X-Content-Type-Options": "nosniff"},
        )
    from urllib.parse import quote

    ascii_fallback = re.sub(r"[^\x20-\x7e]+", "_", download_name).replace('"', "_")
    return Response(
        content=fallback_bytes or b"",
        media_type=media_type,
        headers={
            "Content-Disposition": f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{quote(download_name)}",
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.get("/library/artifacts/{artifact_id}/download")
async def download_user_artifact(artifact_id: str, current_user: dict = Depends(get_current_user)):
    """Download a DualMind-generated PDF or DOCX artifact."""
    try:
        disk_path, download_name, media_type = await asyncio.to_thread(
            resolve_artifact_download, current_user["user_id"], artifact_id
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    return FileResponse(
        path=str(disk_path),
        media_type=media_type,
        filename=download_name,
        headers={"X-Content-Type-Options": "nosniff"},
    )


@app.delete("/library/artifacts/{artifact_id}")
async def remove_user_artifact(artifact_id: str, current_user: dict = Depends(get_current_user)):
    removed = await asyncio.to_thread(delete_library_artifact, current_user["user_id"], artifact_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Artifact not found")
    return {"deleted": True, "id": artifact_id}


@app.get("/ontology")
async def get_ontology_state(current_user: dict = Depends(get_current_user)):
    """Inspect the active evolving ontology, learned aliases, and candidate proposals."""
    from .rag.ontology import get_ontology_registry

    state = get_ontology_registry().get_state_snapshot()
    data = state.model_dump()
    for cand in (data.get("candidates") or {}).values():
        if isinstance(cand, dict):
            cand["source_documents"] = []
    return data


# ========== MEMORY & CONTEXT ENGINE ENDPOINTS ==========

@app.get("/memory/diary")
async def get_memory_diary(
    workspace_id: Optional[str] = None,
    current_user: dict = Depends(get_current_user),
):
    from .memory.store import get_memory_store

    tenant_id = _resolve_tenant_id(current_user)
    blocks = get_memory_store().get_diary_blocks(tenant_id, current_user["user_id"], scope_id=workspace_id)
    return {"blocks": [b.model_dump(mode="json") for b in blocks]}


@app.put("/memory/diary")
async def update_memory_diary(
    req: DiaryUpdateRequest,
    current_user: dict = Depends(get_current_user),
):
    from .memory.schemas import DiaryBlockLabel, DiaryScopeType
    from .memory.store import get_memory_store

    tenant_id = _resolve_tenant_id(current_user)
    try:
        lbl = DiaryBlockLabel(req.block_label)
    except ValueError:
        raise HTTPException(400, f"Invalid block_label: {req.block_label}")

    scope_type = DiaryScopeType.WORKSPACE if req.workspace_id else DiaryScopeType.USER
    scope_id = req.workspace_id or current_user["user_id"]
    try:
        block = get_memory_store().upsert_diary_block(
            tenant_id=tenant_id,
            user_id=current_user["user_id"],
            scope_type=scope_type,
            scope_id=scope_id,
            block_label=lbl,
            action=req.action,
            content=req.content,
            source_origin="user_explicit",
        )
        from .cache import get_cache_manager

        get_cache_manager().invalidate_user(current_user["user_id"])
        return {"block": block.model_dump(mode="json")}
    except ValueError as err:
        raise HTTPException(400, str(err))


@app.post("/memory/search")
async def search_personal_memory(
    req: MemorySearchRequest,
    current_user: dict = Depends(get_current_user),
):
    from .memory.schemas import MemoryToolContext
    from .memory.tools import memory_search

    ctx = MemoryToolContext(
        tenant_id=_resolve_tenant_id(current_user),
        user_id=current_user["user_id"],
    )
    hits = memory_search(ctx, query=req.query, as_of=req.as_of, entities=req.entities, limit=req.limit)
    return {"facts": hits}


@app.post("/conversations/{conversation_id}/messages/{message_id}/branch")
async def switch_or_create_branch(
    conversation_id: str,
    message_id: str,
    req: BranchSwitchRequest,
    current_user: dict = Depends(get_current_user),
):
    """Switch active conversation branch leaf or append a branched user turn."""
    from .memory.schemas import ContentBlock, MemoryMessage, MessageRole
    from .memory.store import get_memory_store

    tenant_id = _resolve_tenant_id(current_user)
    store = get_memory_store()
    conv = store.get_conversation(tenant_id, current_user["user_id"], conversation_id)
    if conv is None:
        raise HTTPException(404, "Conversation not found")

    if req.new_user_message:
        msg = store.append_message(
            MemoryMessage(
                tenant_id=tenant_id,
                conversation_id=conversation_id,
                user_id=current_user["user_id"],
                parent_message_id=message_id,
                role=MessageRole.USER,
                content_blocks=[ContentBlock(type="text", text=req.new_user_message)],
                plain_text=req.new_user_message,
            )
        )
        return {"active_leaf_id": msg.message_id, "sibling_index": msg.sibling_index}

    target_leaf = req.target_leaf_id or message_id
    updated = store.update_conversation(
        tenant_id, current_user["user_id"], conversation_id, active_leaf_id=target_leaf
    )
    return {"active_leaf_id": updated.active_leaf_id if updated else target_leaf}


@app.delete("/memory/gdpr-erase")
async def gdpr_erase_user_memory(current_user: dict = Depends(get_current_user)):
    """GDPR Right to Erasure: purge all personal memory from Supabase + Neo4j."""
    from .memory.neo4j_memory import erase_user_memory_graph
    from .memory.store import get_memory_store

    tenant_id = _resolve_tenant_id(current_user)
    user_id = current_user["user_id"]

    store_counts = get_memory_store().erase_all_user_memory(tenant_id, user_id)
    neo4j_erased = erase_user_memory_graph(tenant_id, user_id)
    erase_user_library_storage(user_id)

    # Also clean legacy chat_sessions / chat_messages in Supabase if configured
    try:
        sess = supabase.table("chat_sessions").select("id").eq("user_id", user_id).execute()
        for s in sess.data or []:
            supabase.table("chat_messages").delete().eq("session_id", s["id"]).execute()
        supabase.table("chat_sessions").delete().eq("user_id", user_id).execute()
    except Exception as exc:
        print(f"Legacy chat erase warning: {exc}")

    from .cache import get_cache_manager

    get_cache_manager().invalidate_user(user_id)

    return {
        "erased": True,
        "supabase_counts": store_counts,
        "neo4j_erased": neo4j_erased,
    }


@app.get("/cache/stats")
async def get_cache_stats(current_user: dict = Depends(get_current_user)):
    """Return runtime statistics for SHA-256 Direct, Semantic, Retrieval, and Embedding caches."""
    from .cache import get_cache_manager

    return get_cache_manager().stats()
