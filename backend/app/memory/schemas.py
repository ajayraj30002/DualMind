"""
Pydantic Schemas for the Multi-Tenant AI Assistant Memory & Context Engine.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class MessageRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"
    REASONING = "reasoning"


class MessageStatus(str, Enum):
    STREAMING = "streaming"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    ERROR = "error"


class DiaryScopeType(str, Enum):
    USER = "user"
    WORKSPACE = "workspace"


class DiaryBlockLabel(str, Enum):
    USER_PROFILE = "user_profile"
    RESPONSE_PREFERENCES = "response_preferences"
    STANDING_INSTRUCTIONS = "standing_instructions"
    ACTIVE_PROJECTS = "active_projects"


class ContentBlock(BaseModel):
    type: Literal["text", "tool_use", "tool_result", "citations", "ats_card"] = "text"
    text: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_name: Optional[str] = None
    tool_input: Optional[Dict[str, Any]] = None
    tool_output: Optional[Any] = None
    citations: Optional[List[Dict[str, Any]]] = None
    data: Optional[Dict[str, Any]] = None


class ConversationRecord(BaseModel):
    tenant_id: str
    conversation_id: str
    user_id: str
    workspace_id: Optional[str] = None
    is_incognito: bool = False
    title: str = "New Chat"
    active_leaf_id: Optional[str] = None
    active_leaf_ts: Optional[datetime] = None
    summary_text: Optional[str] = None
    summary_up_to_id: Optional[str] = None
    summary_token_count: int = 0
    session_metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class MemoryMessage(BaseModel):
    tenant_id: str
    message_id: str = Field(default_factory=lambda: str(uuid4()))
    conversation_id: str
    user_id: str
    parent_message_id: Optional[str] = None
    parent_created_at: Optional[datetime] = None
    sibling_index: int = 0
    role: MessageRole
    content_blocks: List[ContentBlock] = Field(default_factory=list)
    plain_text: str = ""
    embedding: Optional[List[float]] = None
    token_count: int = 0
    routing_meta: Optional[Dict[str, Any]] = None
    token_usage: Optional[Dict[str, Any]] = None
    status: MessageStatus = MessageStatus.COMPLETED
    created_at: datetime = Field(default_factory=utc_now)


class DiaryBlock(BaseModel):
    tenant_id: str
    user_id: str
    scope_type: DiaryScopeType = DiaryScopeType.USER
    scope_id: str
    block_label: DiaryBlockLabel
    block_value: str = Field(..., max_length=2500)
    source_origin: Literal["user_explicit", "agent_confirmed"] = "user_explicit"
    version: int = 1
    updated_at: datetime = Field(default_factory=utc_now)


class MemoryFact(BaseModel):
    tenant_id: str
    fact_id: str = Field(default_factory=lambda: str(uuid4()))
    user_id: str
    entity_key: str
    predicate: str
    fact_value: str
    fact_text: str
    embedding: List[float] = Field(default_factory=list)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    valid_from: datetime = Field(default_factory=utc_now)
    valid_to: Optional[datetime] = None
    ingested_at: datetime = Field(default_factory=utc_now)
    source_message_id: str
    source_conversation_id: str
    provenance: Literal["user_turn", "confirmed_action"] = "user_turn"


class ExtractedFactCandidate(BaseModel):
    entity_key: str
    predicate: str
    fact_value: str
    fact_text: str
    importance: float = Field(default=0.6, ge=0.0, le=1.0)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    valid_from: Optional[datetime] = None
    provenance: Literal["user_turn", "confirmed_action"] = "user_turn"


class ContextZones(BaseModel):
    zone_a_static_prefix: str
    zone_a_tools_json: str
    zone_b_frozen_diary: str
    zone_c_summary_text: str = ""
    zone_c_messages: List[MemoryMessage] = Field(default_factory=list)
    zone_d_volatile_suffix: str
    zone_d_user_message: str
    token_breakdown: Dict[str, int] = Field(default_factory=dict)


class AssembledContext(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    system_instruction: str
    history_messages: List[Dict[str, Any]] = Field(default_factory=list)
    volatile_user_prompt: str
    tool_schemas: List[Dict[str, Any]] = Field(default_factory=list)
    zones: ContextZones
    cache_prefix_hash: str
    total_tokens: int


class ConversationSearchHit(BaseModel):
    conversation_id: str
    title: str = "Chat"
    rrf_score: float
    matched_message_ids: List[str] = Field(default_factory=list)
    snippet_turns: List[Dict[str, Any]] = Field(default_factory=list)


class MemorySearchHit(BaseModel):
    fact_id: str
    entity_key: str
    predicate: str
    fact_value: str
    fact_text: str
    score: float
    importance: float
    valid_from: datetime
    valid_to: Optional[datetime] = None
    source_message_id: str
    source_conversation_id: Optional[str] = None
    sources: List[str] = Field(default_factory=list)


class MemoryToolContext(BaseModel):
    """Server-side authenticated context; NEVER exposed as LLM tool arguments."""

    tenant_id: str
    user_id: str
    conversation_id: Optional[str] = None
    workspace_id: Optional[str] = None
    is_incognito: bool = False


class CompactionResult(BaseModel):
    compacted: bool = False
    evicted_count: int = 0
    new_summary_up_to_id: Optional[str] = None
    summary_token_count: int = 0
    summary_text: str = ""
