from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Sequence, TypeVar

T = TypeVar("T")

WHITESPACE_RE = re.compile(r"\s+")
ARTICLE_QUERY_RE = re.compile(r"(?:стат(?:ья|ью|ьи)|ст\.?)\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
PART_RE = re.compile(r"^(\d+)\.\s")


def normalize_text(value: str) -> str:
    return WHITESPACE_RE.sub(" ", value).strip()


def article_sort_key(article_number: str) -> tuple[int, int]:
    parts = article_number.split(".")
    left = int(parts[0])
    right = int(parts[1]) if len(parts) > 1 else 0
    return (left, right)


def part_sort_key(part_number: str | None) -> tuple[int, str]:
    if part_number is None:
        return (0, "")
    if part_number.isdigit():
        return (1, f"{int(part_number):04d}")
    return (2, part_number)


def batched(items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    for index in range(0, len(items), size):
        yield items[index : index + size]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def jsonl_write(path: Path, records: Iterable[dict]) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))
