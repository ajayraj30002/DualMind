from fastapi import HTTPException, Depends, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from supabase import create_client, Client
from datetime import datetime, timedelta
import jwt
import bcrypt
import smtplib
import secrets
import threading
import time
import os
import uuid
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from .config import Config

security = HTTPBearer()

# Initialize Supabase client
supabase: Client = create_client(Config.SUPABASE_URL, Config.SUPABASE_ANON_KEY)

# SMTP Configuration
SMTP_EMAIL = Config.SMTP_EMAIL
SMTP_APP_PASSWORD = Config.SMTP_APP_PASSWORD
SMTP_HOST = Config.SMTP_HOST
SMTP_PORT = Config.SMTP_PORT

_AUTH_LOCK = threading.Lock()
_REVOKED_REFRESH_JTIS: dict[str, float] = {}
_SIGNIN_FAILURES: dict[str, list[float]] = {}
_OTP_FAILURES: dict[str, int] = {}

_SIGNIN_WINDOW_SECONDS = 300.0
_SIGNIN_MAX_FAILURES = 10
_OTP_MAX_FAILURES = 5


def _require_jwt_secret() -> str:
    env_secret = (os.getenv("JWT_SECRET_KEY") or "").strip().strip('"').strip("'") or None
    secret = Config.JWT_SECRET_KEY or env_secret
    if not secret:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Authentication secret is not configured",
        )
    return secret


def _prune_revoked_jtis_locked(now: float) -> None:
    expired = [jti for jti, exp in _REVOKED_REFRESH_JTIS.items() if exp <= now]
    for jti in expired:
        _REVOKED_REFRESH_JTIS.pop(jti, None)


def revoke_refresh_jti(jti: str | None, exp: float | int | None = None) -> None:
    if not jti:
        return
    now = time.time()
    ttl_default = now + (Config.JWT_REFRESH_EXPIRY_DAYS * 86400)
    exp_ts = float(exp) if isinstance(exp, (int, float)) else ttl_default
    with _AUTH_LOCK:
        _prune_revoked_jtis_locked(now)
        _REVOKED_REFRESH_JTIS[jti] = exp_ts


def revoke_refresh_token(refresh_token: str | None) -> None:
    if not refresh_token:
        return
    try:
        payload = jwt.decode(
            refresh_token,
            _require_jwt_secret(),
            algorithms=[Config.JWT_ALGORITHM],
            options={"verify_exp": False},
        )
        if payload.get("type") == "refresh":
            revoke_refresh_jti(payload.get("jti"), payload.get("exp"))
    except Exception:
        pass


def check_signin_rate_limit(rate_key: str) -> None:
    now = time.time()
    with _AUTH_LOCK:
        attempts = [t for t in _SIGNIN_FAILURES.get(rate_key, []) if now - t < _SIGNIN_WINDOW_SECONDS]
        if attempts:
            _SIGNIN_FAILURES[rate_key] = attempts
        else:
            _SIGNIN_FAILURES.pop(rate_key, None)
        if len(attempts) >= _SIGNIN_MAX_FAILURES:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many failed sign-in attempts. Please wait a few minutes and try again.",
            )


def record_signin_failure(rate_key: str) -> None:
    now = time.time()
    with _AUTH_LOCK:
        attempts = [t for t in _SIGNIN_FAILURES.get(rate_key, []) if now - t < _SIGNIN_WINDOW_SECONDS]
        attempts.append(now)
        _SIGNIN_FAILURES[rate_key] = attempts


def clear_signin_failures(rate_key: str) -> None:
    with _AUTH_LOCK:
        _SIGNIN_FAILURES.pop(rate_key, None)


def create_access_token(data: dict) -> str:
    """Create short-lived JWT access token"""
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(minutes=Config.JWT_EXPIRY_MINUTES)
    to_encode.update({"exp": expire, "type": "access"})
    return jwt.encode(to_encode, _require_jwt_secret(), algorithm=Config.JWT_ALGORITHM)


def create_refresh_token(data: dict) -> str:
    """Create rotating JWT refresh token for silent session renewal"""
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(days=Config.JWT_REFRESH_EXPIRY_DAYS)
    to_encode.update({"exp": expire, "type": "refresh", "jti": uuid.uuid4().hex})
    return jwt.encode(to_encode, _require_jwt_secret(), algorithm=Config.JWT_ALGORITHM)


def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)) -> dict:
    """Verify short-lived JWT access token and return user payload"""
    token = credentials.credentials
    
    try:
        payload = jwt.decode(
            token,
            _require_jwt_secret(),
            algorithms=[Config.JWT_ALGORITHM]
        )
        if payload.get("type") == "refresh":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token type",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token expired",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
            headers={"WWW-Authenticate": "Bearer"},
        )


def get_current_user(payload: dict = Depends(verify_token)) -> dict:
    """Get current user from token payload"""
    user_id = payload.get("sub")
    email = payload.get("email")
    
    if not user_id or not email:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token payload"
        )
    
    try:
        response = supabase.table("users").select("*").eq("id", user_id).execute()
        if not response.data:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="User not found"
            )
        
        user = response.data[0]
        # Treat missing column or null (None) as True for legacy users
        # Only explicitly False will trigger the 403
        if user.get("is_verified") is False:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Email not verified. Please verify your email first."
            )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication error"
        )
    
    # verified user returned
    return {"user_id": user_id, "email": email}


def verify_refresh_token(refresh_token: str, consume: bool = False) -> dict:
    """Validate a refresh token and confirm the user still exists and is verified."""
    try:
        payload = jwt.decode(
            refresh_token,
            _require_jwt_secret(),
            algorithms=[Config.JWT_ALGORITHM],
        )
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid refresh token")

    if payload.get("type") != "refresh":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid refresh token type")

    jti = payload.get("jti")
    if jti:
        now = time.time()
        with _AUTH_LOCK:
            _prune_revoked_jtis_locked(now)
            if jti in _REVOKED_REFRESH_JTIS:
                raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh token has been revoked")

    user_id = payload.get("sub")
    email = payload.get("email")
    if not user_id or not email:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid refresh token payload")

    try:
        response = supabase.table("users").select("*").eq("id", user_id).execute()
        if not response.data:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found")
        if response.data[0].get("is_verified") is False:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Account is not verified")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh authentication error")
    if consume and jti:
        revoke_refresh_jti(jti, payload.get("exp"))

    # verified user returned
    return {"user_id": user_id, "email": email}


# ========== OTP FUNCTIONS ==========

def generate_otp() -> str:
    """Generate a 6-digit OTP"""
    return f"{secrets.randbelow(900000) + 100000}"


def send_otp_email(to_email: str, otp: str, full_name: str = "") -> bool:
    """Send OTP email using SMTP"""
    try:
        if not SMTP_EMAIL or not SMTP_APP_PASSWORD:
            print("SMTP credentials not configured")
            return False
        
        subject = "DualMind - Email Verification OTP"
        body = f"""Hello {full_name or 'there'},

Your OTP for email verification is: {otp}

This OTP is valid for 5 minutes.

If you didn't request this, please ignore this email.

- DualMind Team"""
        
        msg = MIMEMultipart()
        msg['From'] = f"DualMind <{SMTP_EMAIL}>"
        msg['To'] = to_email
        msg['Subject'] = subject
        msg.attach(MIMEText(body, 'plain'))
        
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
            server.starttls()
            server.login(SMTP_EMAIL, SMTP_APP_PASSWORD)
            server.send_message(msg)
        
        return True
    except Exception as e:
        print(f"SMTP error: {e}")
        return False


def store_otp(email: str, otp: str, full_name: str = "", hashed_password: str = "") -> bool:
    """Store OTP in Supabase"""
    try:
        # Delete any existing OTP for this email
        supabase.table("otp_verifications").delete().eq("email", email).execute()
        
        expires_at = (datetime.utcnow() + timedelta(minutes=5)).isoformat()
        supabase.table("otp_verifications").insert({
            "email": email,
            "otp": otp,
            "full_name": full_name,
            "hashed_password": hashed_password,
            "expires_at": expires_at
        }).execute()
        with _AUTH_LOCK:
            _OTP_FAILURES.pop(email.lower(), None)
        return True
    except Exception as e:
        print(f"Store OTP error: {e}")
        return False


def verify_otp(email: str, otp: str) -> bool:
    """Verify OTP from Supabase"""
    try:
        response = supabase.table("otp_verifications")\
            .select("*")\
            .eq("email", email)\
            .eq("email", email)\
            .execute()
        
        if not response.data:
            return False
        
        record = response.data[0]
        if not secrets.compare_digest(str(record.get("otp", "")), str(otp)):
            email_key = email.lower()
            with _AUTH_LOCK:
                failures = _OTP_FAILURES.get(email_key, 0) + 1
                _OTP_FAILURES[email_key] = failures
            if failures >= _OTP_MAX_FAILURES:
                supabase.table("otp_verifications").delete().eq("email", email).execute()
                with _AUTH_LOCK:
                    _OTP_FAILURES.pop(email_key, None)
            return False
        with _AUTH_LOCK:
            _OTP_FAILURES.pop(email.lower(), None)
        expires_at = datetime.fromisoformat(record["expires_at"])
        
        if datetime.utcnow() > expires_at:
            supabase.table("otp_verifications").delete().eq("email", email).execute()
            return False
        
        return True
    except Exception as e:
        print(f"Verify OTP error: {e}")
        return False


def get_otp_record(email: str) -> dict:
    """Get OTP record for email"""
    try:
        response = supabase.table("otp_verifications")\
            .select("*")\
            .eq("email", email)\
            .execute()
        return response.data[0] if response.data else None
    except Exception as e:
        print(f"Get OTP record error: {e}")
        return None


def create_user_from_otp(email: str) -> dict:
    """Create a verified user from OTP record"""
    try:
        # Get OTP record
        record = get_otp_record(email)
        if not record:
            return None
        
        # Create user
        response = supabase.table("users").insert({
            "email": email,
            "hashed_password": record["hashed_password"],
            "full_name": record["full_name"],
            "is_verified": True,
            "created_at": datetime.utcnow().isoformat()
        }).execute()
        with _AUTH_LOCK:
            _OTP_FAILURES.pop(email.lower(), None)
        
        if response.data:
            # Delete OTP record after successful user creation
            supabase.table("otp_verifications").delete().eq("email", email).execute()
            return response.data[0]
        
        return None
    except Exception as e:
        print(f"Create user from OTP error: {e}")
        return None


def delete_otp_record(email: str) -> bool:
    """Delete OTP record for email"""
    try:
        supabase.table("otp_verifications").delete().eq("email", email).execute()
        return True
    except Exception as e:
        print(f"Delete OTP error: {e}")
        return False


# ========== GOOGLE OIDC ID TOKEN VERIFICATION ==========

_GOOGLE_JWKS_URL = "https://www.googleapis.com/oauth2/v3/certs"
_GOOGLE_ISSUERS = frozenset({"accounts.google.com", "https://accounts.google.com"})
_google_jwk_client = None


def verify_google_id_token(raw_token: str) -> dict:
    """
    Cryptographically verify a Google OIDC ID token against Google's public certs,
    enforcing issuer, audience, expiration, and verified email claims.
    """
    client_id = Config.get_google_client_id()
    if not client_id:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Google Sign-In is not configured on the server.",
        )

    token = (raw_token or "").strip()
    if not token or token.count(".") != 2 or len(token) > 8192:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Google ID token format.",
        )

    claims = None
    try:
        from google.oauth2 import id_token as google_id_token
        from google.auth.transport import requests as google_requests

        claims = google_id_token.verify_oauth2_token(
            token,
            google_requests.Request(),
            audience=client_id,
            clock_skew_in_seconds=10,
        )
    except ImportError:
        # Cryptographic JWKS fallback when google-auth is unavailable
        try:
            global _google_jwk_client
            if _google_jwk_client is None:
                _google_jwk_client = jwt.PyJWKClient(_GOOGLE_JWKS_URL)
            signing_key = _google_jwk_client.get_signing_key_from_jwt(token)
            claims = jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256"],
                audience=client_id,
                leeway=10,
            )
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired Google ID token.",
            )
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired Google ID token.",
        )

    if not isinstance(claims, dict):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed Google ID token claims.",
        )

    if claims.get("iss") not in _GOOGLE_ISSUERS:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Untrusted Google ID token issuer.",
        )

    aud = claims.get("aud")
    if aud != client_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Google ID token audience mismatch.",
        )

    azp = claims.get("azp")
    if azp and azp != client_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Google ID token authorized party mismatch.",
        )

    if claims.get("email_verified") is not True:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Google email address is not verified.",
        )

    email = str(claims.get("email") or "").strip().lower()
    if not email or "@" not in email:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Google ID token did not include a valid email address.",
        )

    return {
        "email": email,
        "sub": str(claims.get("sub") or ""),
        "name": str(claims.get("name") or ""),
    }
