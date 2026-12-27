from pydantic import BaseModel, ConfigDict, EmailStr
from typing import Optional, List
from datetime import datetime

# ========== AUTH SCHEMAS ==========
class SignUpRequest(BaseModel):
    email: EmailStr
    password: str
    full_name: Optional[str] = None

class SignUpResponse(BaseModel):
    message: str
    user_id: str
    email: str
    requires_otp: bool = True

class VerifyOTPRequest(BaseModel):
    email: EmailStr
    otp: str

class VerifyOTPResponse(BaseModel):
    message: str
    user_id: str
    email: str
    access_token: str
    refresh_token: Optional[str] = None
    token_type: str = "bearer"

class ResendOTPRequest(BaseModel):
    email: EmailStr

class SignInRequest(BaseModel):
    email: EmailStr
    password: str


class GoogleSignInRequest(BaseModel):
    id_token: str

class SignInResponse(BaseModel):
    message: str
    access_token: str
    refresh_token: Optional[str] = None
    token_type: str = "bearer"
    user_id: str
    email: str

class RefreshTokenRequest(BaseModel):
    refresh_token: str

class RefreshTokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    user_id: str
    email: str

class TokenData(BaseModel):
    email: Optional[str] = None
    user_id: Optional[str] = None

# ========== RAG SCHEMAS ==========
class AttachmentMetadata(BaseModel):
    filename: str
    mime_type: Optional[str] = None
    size_bytes: Optional[int] = None
    page_count: Optional[int] = None
    chunk_count: Optional[int] = None


class QueryRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    question: str
    search_type: str = "hybrid"
    include_sources: bool = True
    uploaded_document: Optional[str] = None
    model: Optional[str] = None
    # Stage 0 deterministic UI directives & attachment metadata
    model_pin: Optional[str] = None  # e.g. "reasoning", "fast", "flagship", or explicit model ID
    web_search: Optional[str] = None  # e.g. "force", "auto", "off"
    deep_research: bool = False
    incognito: bool = False
    attachments: Optional[List[AttachmentMetadata]] = None
    workspace_id: Optional[str] = None
    parent_message_id: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    sources: Optional[List[dict]] = None
    search_type_used: str
    resume_analysis: Optional[dict] = None
    routing_metadata: Optional[dict] = None
    session_title: Optional[str] = None

class UploadResponse(BaseModel):
    message: str
    filename: str
    chunk_count: int

class CreateSessionRequest(BaseModel):
    title: Optional[str] = "New Chat"


class UserDocumentResponse(BaseModel):
    id: str
    filename: str
    uploaded_at: datetime
    chunk_count: int


class CreateArtifactRequest(BaseModel):
    title: str
    content: str
    format: str = "pdf"
    session_id: Optional[str] = None
    sources: Optional[List[dict]] = None


# ========== MEMORY ENGINE SCHEMAS ==========
class DiaryUpdateRequest(BaseModel):
    block_label: str
    action: str = "replace"
    content: str
    workspace_id: Optional[str] = None


class MemorySearchRequest(BaseModel):
    query: str
    as_of: Optional[datetime] = None
    entities: Optional[List[str]] = None
    limit: int = 8


class BranchSwitchRequest(BaseModel):
    target_leaf_id: Optional[str] = None
    new_user_message: Optional[str] = None
