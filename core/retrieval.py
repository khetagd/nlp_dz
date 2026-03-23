from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.config import Settings
from core.corpus import build_search_text, load_corpus
from core.logging_utils import get_logger
from core.schemas import CorpusChunk, Source
from core.utils import batched, ensure_parent, estimate_tokens, utc_now_iso

logger = get_logger("core.retrieval")


@dataclass
class RetrievalHit:
    chunk: CorpusChunk
    score: float


class Retriever:
    def search(self, query: str, top_k: int) -> list[RetrievalHit]:
        raise NotImplementedError


class TfidfRetriever(Retriever):
    def __init__(self, docs: list[CorpusChunk], vectorizer: TfidfVectorizer, matrix: Any):
        self.docs = docs
        self.vectorizer = vectorizer
        self.matrix = matrix

    def search(self, query: str, top_k: int) -> list[RetrievalHit]:
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.matrix).ravel()
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            RetrievalHit(chunk=self.docs[index], score=float(scores[index]))
            for index in top_indices
            if scores[index] > 0
        ]


class OpenAIEmbeddingClient:
    def __init__(self, settings: Settings):
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required for the OpenAI retrieval backend.")
        from openai import OpenAI

        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_embedding_model
        self.batch_size = settings.openai_embedding_batch_size

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        total_batches = ceil(len(texts) / self.batch_size) if texts else 0
        for batch_index, batch in enumerate(batched(texts, self.batch_size), start=1):
            logger.info(
                "Embedding batch",
                extra={
                    "batch_index": batch_index,
                    "batch_size": len(batch),
                    "embedding_model": self.model,
                    "total_batches": total_batches,
                },
            )
            response = self.client.embeddings.create(
                model=self.model,
                input=list(batch),
                encoding_format="float",
            )
            ordered = sorted(response.data, key=lambda item: item.index)
            vectors.extend(item.embedding for item in ordered)
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        response = self.client.embeddings.create(
            model=self.model,
            input=query,
            encoding_format="float",
        )
        return np.asarray(response.data[0].embedding, dtype=np.float32)


class OpenAIRetriever(Retriever):
    def __init__(self, docs: list[CorpusChunk], vectors: np.ndarray, embedder: OpenAIEmbeddingClient):
        self.docs = docs
        self.vectors = _normalize_rows(vectors)
        self.embedder = embedder

    def search(self, query: str, top_k: int) -> list[RetrievalHit]:
        query_vector = _normalize_rows(self.embedder.embed_query(query).reshape(1, -1)).ravel()
        scores = self.vectors @ query_vector
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            RetrievalHit(chunk=self.docs[index], score=float(scores[index]))
            for index in top_indices
            if scores[index] > 0
        ]


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _backend_artifact_path(index_dir: Path, backend: str) -> Path:
    if backend == "tfidf":
        return index_dir / "tfidf_index.pkl"
    if backend == "openai":
        return index_dir / "openai_vectors.npy"
    raise ValueError(f"Unsupported retrieval backend: {backend}")


def ensure_index(settings: Settings) -> Path:
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = settings.index_dir / "metadata.json"
    requested_backend = settings.resolved_retrieval_backend
    if not metadata_path.exists():
        build_index(settings)
        return metadata_path

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("docs_path") != str(settings.corpus_path):
        build_index(settings)
        return metadata_path
    if metadata.get("backend") != requested_backend:
        build_index(settings)
        return metadata_path
    if not _backend_artifact_path(settings.index_dir, requested_backend).exists():
        build_index(settings)
        return metadata_path

    docs_mtime = settings.corpus_path.stat().st_mtime
    meta_mtime = metadata_path.stat().st_mtime
    if docs_mtime > meta_mtime:
        build_index(settings)
    return metadata_path


def build_index(settings: Settings) -> dict[str, Any]:
    docs = load_corpus(settings.corpus_path)
    search_texts = [build_search_text(doc) for doc in docs]
    backend = settings.resolved_retrieval_backend
    token_estimate = sum(estimate_tokens(text) for text in search_texts)

    metadata: dict[str, Any] = {
        "backend": backend,
        "docs_path": str(settings.corpus_path),
        "corpus_chunks": len(docs),
        "built_at": utc_now_iso(),
    }

    logger.info(
        "Building retrieval index",
        extra={
            "backend": backend,
            "corpus_chunks": len(docs),
            "docs_path": str(settings.corpus_path),
            "index_dir": str(settings.index_dir),
            "token_estimate": token_estimate,
        },
    )

    if backend == "tfidf":
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
        matrix = vectorizer.fit_transform(search_texts)
        ensure_parent(settings.index_dir / "tfidf_index.pkl")
        with (settings.index_dir / "tfidf_index.pkl").open("wb") as handle:
            pickle.dump({"vectorizer": vectorizer, "matrix": matrix}, handle)
        metadata["token_estimate"] = token_estimate

    elif backend == "openai":
        embedder = OpenAIEmbeddingClient(settings)
        vectors = embedder.embed_texts(search_texts)
        np.save(settings.index_dir / "openai_vectors.npy", vectors)
        metadata["embedding_model"] = settings.openai_embedding_model
        metadata["embedding_batch_size"] = settings.openai_embedding_batch_size
        metadata["token_estimate"] = token_estimate

    else:
        raise ValueError(f"Unsupported retrieval backend: {backend}")

    (settings.index_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Retrieval index built", extra=metadata)
    return metadata


def load_retriever(settings: Settings) -> Retriever:
    ensure_index(settings)
    metadata = json.loads((settings.index_dir / "metadata.json").read_text(encoding="utf-8"))
    docs = load_corpus(settings.corpus_path)
    backend = metadata["backend"]

    if backend == "tfidf":
        with (settings.index_dir / "tfidf_index.pkl").open("rb") as handle:
            payload = pickle.load(handle)
        return TfidfRetriever(docs=docs, vectorizer=payload["vectorizer"], matrix=payload["matrix"])

    if backend == "openai":
        vectors = np.load(settings.index_dir / "openai_vectors.npy")
        embedder = OpenAIEmbeddingClient(settings)
        return OpenAIRetriever(docs=docs, vectors=vectors, embedder=embedder)

    raise ValueError(f"Unsupported retrieval backend in metadata: {backend}")


def hits_to_sources(hits: list[RetrievalHit]) -> list[Source]:
    return [
        Source(
            doc_id=hit.chunk.doc_id,
            article_number=hit.chunk.article_number,
            part_number=hit.chunk.part_number,
            title=hit.chunk.title,
            quote=hit.chunk.text,
            source_url=hit.chunk.source_url,
            score=round(hit.score, 6),
        )
        for hit in hits
    ]
