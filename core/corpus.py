from __future__ import annotations

import json
from pathlib import Path

from core.schemas import CorpusChunk
from core.utils import article_sort_key, ensure_parent, jsonl_write, part_sort_key


def load_corpus(path: Path) -> list[CorpusChunk]:
    if not path.exists():
        raise FileNotFoundError(f"Corpus file was not found: {path}")

    items: list[CorpusChunk] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = json.loads(line)
            items.append(CorpusChunk.model_validate(payload))

    items.sort(key=lambda item: (article_sort_key(item.article_number), part_sort_key(item.part_number)))
    return items


def save_corpus(path: Path, docs: list[CorpusChunk]) -> None:
    ensure_parent(path)
    jsonl_write(path, [doc.model_dump() for doc in docs])


def build_search_text(doc: CorpusChunk) -> str:
    parts = [
        f"статья {doc.article_number}",
        doc.title,
    ]
    if doc.part_number:
        parts.append(f"часть {doc.part_number}")
    parts.append(doc.text)
    return " ".join(parts)

