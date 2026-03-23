from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class CorpusChunk(BaseModel):
    doc_id: str
    article_number: str
    part_number: str | None = None
    title: str
    text: str
    chapter: str | None = None
    section: str | None = None
    source_url: str
    snapshot_date: str


class Source(BaseModel):
    doc_id: str
    article_number: str
    part_number: str | None = None
    title: str
    quote: str
    source_url: str
    score: float | None = None


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=10)
    history: list[ChatTurn] = Field(default_factory=list)


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]
    retrieval_backend: str
    generation_mode: str
    fallback_used: bool
    refusal: bool = False
    latency_ms: int


class HealthResponse(BaseModel):
    status: Literal["ok"]
    corpus_path: str
    index_dir: str
    corpus_chunks: int
    retrieval_backend: str
    generation_mode: str

