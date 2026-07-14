"""Pydantic request models for the AgriPal backend.

Responses are returned as plain dicts (assembled from the existing AgroBot
runtime + saved eval files) so we don't have to keep a second copy of the
evaluation schema in sync; requests are validated strictly.
"""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str

    @field_validator("content")
    @classmethod
    def _content_not_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("message content must not be empty")
        return v


class ChatRequest(BaseModel):
    messages: List[Message] = Field(..., min_length=1)
    conversation_id: Optional[str] = None
    # "finetuned" is the only supported live chat mode; kept for forward-compat.
    mode: Optional[str] = "finetuned"

    @field_validator("messages")
    @classmethod
    def _last_is_user(cls, v: List[Message]) -> List[Message]:
        if v[-1].role != "user":
            raise ValueError("the last message must have role 'user' to generate a reply")
        return v
