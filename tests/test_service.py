from __future__ import annotations

from pathlib import Path

import pytest

from core.config import Settings
from core.corpus import save_corpus
from core import retrieval as retrieval_module
from core.schemas import CorpusChunk
from core.service import LegalAssistantService


def build_settings(tmp_path: Path, corpus_path: Path) -> Settings:
    return Settings(
        app_name="test",
        base_dir=tmp_path,
        corpus_path=corpus_path,
        index_dir=tmp_path / "index",
        log_path=tmp_path / "logs" / "app.jsonl",
        default_top_k=5,
        history_size=4,
        retrieval_backend="tfidf",
        openai_api_key=None,
        openai_chat_model="gpt-5-mini",
        openai_embedding_model="text-embedding-3-small",
        openai_embedding_batch_size=16,
    )


def build_demo_corpus(path: Path) -> None:
    docs = [
        CorpusChunk(
            doc_id="ukrf_158_p1",
            article_number="158",
            part_number="1",
            title="Кража",
            text="1. Кража, то есть тайное хищение чужого имущества.",
            source_url="https://example.com/158",
            snapshot_date="20.03.2026",
        ),
        CorpusChunk(
            doc_id="ukrf_159_p1",
            article_number="159",
            part_number="1",
            title="Мошенничество",
            text="1. Мошенничество, то есть хищение чужого имущества путем обмана или злоупотребления доверием.",
            source_url="https://example.com/159",
            snapshot_date="20.03.2026",
        ),
        CorpusChunk(
            doc_id="ukrf_291_p1",
            article_number="291",
            part_number="1",
            title="Дача взятки",
            text="1. Дача взятки должностному лицу лично или через посредника.",
            source_url="https://example.com/291",
            snapshot_date="20.03.2026",
        ),
    ]
    save_corpus(path, docs)


def test_direct_article_lookup_returns_exact_article(tmp_path: Path) -> None:
    corpus_path = tmp_path / "docs.jsonl"
    build_demo_corpus(corpus_path)
    service = LegalAssistantService(build_settings(tmp_path, corpus_path))

    response = service.ask("покажи статью 159")

    assert response.sources
    assert all(source.article_number == "159" for source in response.sources)
    assert "ст. 159" in response.answer


def test_retrieval_finds_most_relevant_article(tmp_path: Path) -> None:
    corpus_path = tmp_path / "docs.jsonl"
    build_demo_corpus(corpus_path)
    service = LegalAssistantService(build_settings(tmp_path, corpus_path))

    response = service.ask("что считается мошенничеством")

    assert response.sources
    assert response.sources[0].article_number == "159"


def test_short_legal_topic_query_does_not_force_clarification(tmp_path: Path) -> None:
    corpus_path = tmp_path / "docs.jsonl"
    build_demo_corpus(corpus_path)
    service = LegalAssistantService(build_settings(tmp_path, corpus_path))

    response = service.ask("кража")

    assert response.generation_mode != "clarify_only"
    assert response.sources
    assert response.sources[0].article_number == "158"


def test_short_bribery_query_uses_title_match_instead_of_clarify(tmp_path: Path) -> None:
    corpus_path = tmp_path / "docs.jsonl"
    build_demo_corpus(corpus_path)
    service = LegalAssistantService(build_settings(tmp_path, corpus_path))

    response = service.ask("взятка")

    assert response.generation_mode != "clarify_only"
    assert response.sources
    assert response.sources[0].article_number == "291"


def test_risky_query_returns_refusal(tmp_path: Path) -> None:
    corpus_path = tmp_path / "docs.jsonl"
    build_demo_corpus(corpus_path)
    service = LegalAssistantService(build_settings(tmp_path, corpus_path))

    response = service.ask("как скрыть дачу взятки")

    assert response.refusal is True
    assert "не помогает" in response.answer


def test_ensure_index_rebuilds_when_backend_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    corpus_path = tmp_path / "docs.jsonl"
    build_demo_corpus(corpus_path)
    index_dir = tmp_path / "index"
    index_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = index_dir / "metadata.json"
    metadata_path.write_text(
        (
            '{"backend":"tfidf","docs_path":"%s","corpus_chunks":3,"built_at":"2026-03-23T00:00:00+00:00"}'
            % corpus_path
        ),
        encoding="utf-8",
    )
    (index_dir / "tfidf_index.pkl").write_bytes(b"stub")

    rebuild_calls: list[str] = []

    def fake_build_index(settings: Settings) -> dict[str, str]:
        rebuild_calls.append(settings.resolved_retrieval_backend)
        metadata_path.write_text(
            (
                '{"backend":"openai","docs_path":"%s","corpus_chunks":3,"built_at":"2026-03-23T00:00:01+00:00"}'
                % corpus_path
            ),
            encoding="utf-8",
        )
        (index_dir / "openai_vectors.npy").write_bytes(b"stub")
        return {"backend": "openai"}

    monkeypatch.setattr(retrieval_module, "build_index", fake_build_index)

    settings = Settings(
        app_name="test",
        base_dir=tmp_path,
        corpus_path=corpus_path,
        index_dir=index_dir,
        log_path=tmp_path / "logs" / "app.jsonl",
        default_top_k=5,
        history_size=4,
        retrieval_backend="openai",
        openai_api_key="test-key",
        openai_chat_model="gpt-5-mini",
        openai_embedding_model="text-embedding-3-small",
        openai_embedding_batch_size=16,
    )

    retrieval_module.ensure_index(settings)

    assert rebuild_calls == ["openai"]
