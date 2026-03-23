from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")


def _resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else BASE_DIR / path


@dataclass(frozen=True)
class Settings:
    app_name: str
    base_dir: Path
    corpus_path: Path
    index_dir: Path
    log_path: Path
    default_top_k: int
    history_size: int
    retrieval_backend: str
    openai_api_key: str | None
    openai_chat_model: str
    openai_embedding_model: str
    openai_embedding_batch_size: int

    @property
    def resolved_retrieval_backend(self) -> str:
        if self.retrieval_backend == "auto":
            return "openai" if self.openai_api_key else "tfidf"
        return self.retrieval_backend

    @property
    def generation_mode(self) -> str:
        return "openai" if self.openai_api_key else "extractive"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        app_name="RAG-ассистент по УК РФ",
        base_dir=BASE_DIR,
        corpus_path=_resolve_path(os.getenv("CORPUS_PATH", "data/processed/docs.jsonl")),
        index_dir=_resolve_path(os.getenv("INDEX_DIR", "data/index")),
        log_path=BASE_DIR / "logs" / "app.jsonl",
        default_top_k=int(os.getenv("DEFAULT_TOP_K", "5")),
        history_size=int(os.getenv("HISTORY_SIZE", "4")),
        retrieval_backend=os.getenv("RETRIEVAL_BACKEND", "auto"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-5-mini"),
        openai_embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        openai_embedding_batch_size=int(os.getenv("OPENAI_EMBEDDING_BATCH_SIZE", "16")),
    )
