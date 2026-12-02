"""Request and response schemas for the public API."""

from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=32_000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=200)
    # Nickname, not a real model name. Unknown nicknames get a 400 from the router.
    model: str = Field(default="fast", min_length=1, max_length=32)
    max_tokens: int = Field(default=512, ge=1, le=8192)
    stream: bool = False
