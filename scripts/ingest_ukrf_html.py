from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import get_settings
from core.corpus import save_corpus
from core.schemas import CorpusChunk
from core.utils import normalize_text

ARTICLE_RE = re.compile(r"^Статья\s+(\d+(?:\.\d+)?)\.\s+(.+)$")
PART_RE = re.compile(r"^(\d+)\.\s+(.*)$")
SNAPSHOT_RE = re.compile(r"Дата сохранения:\s*(\d{2}\.\d{2}\.\d{4})")
EDIT_NOTE_PREFIXES = ("(в ред.", "(см.", "КонсультантПлюс:", "Постановление", "О применении")


@dataclass
class ArticleMeta:
    article_number: str
    title: str
    section: str | None
    chapter: str | None
    anchor_id: str | None


def parse_snapshot_date(html: str) -> str:
    match = SNAPSHOT_RE.search(html)
    if match:
        return match.group(1)
    return "20.03.2026"


def split_article_into_chunks(
    meta: ArticleMeta,
    lines: list[str],
    source_url: str,
    snapshot_date: str,
) -> list[CorpusChunk]:
    cleaned = [
        line
        for line in lines
        if line
        and not line.startswith(EDIT_NOTE_PREFIXES)
        and not line.startswith("Документ предоставлен")
    ]
    if not cleaned:
        return []

    base_doc_id = f"ukrf_{meta.article_number.replace('.', '_')}"
    chunks: list[CorpusChunk] = []

    def emit(part_number: str | None, text_lines: list[str]) -> None:
        if not text_lines:
            return
        suffix = f"_p{part_number}" if part_number else ""
        chunks.append(
            CorpusChunk(
                doc_id=f"{base_doc_id}{suffix}",
                article_number=meta.article_number,
                part_number=part_number,
                title=meta.title,
                text=" ".join(text_lines),
                chapter=meta.chapter,
                section=meta.section,
                source_url=source_url,
                snapshot_date=snapshot_date,
            )
        )

    if not any(PART_RE.match(line) for line in cleaned):
        emit(None, cleaned)
        return chunks

    current_part: str | None = None
    current_lines: list[str] = []

    for line in cleaned:
        if line.startswith("Примечания."):
            emit(current_part, current_lines)
            current_part = "notes"
            current_lines = [line]
            continue

        part_match = PART_RE.match(line)
        if current_part == "notes":
            current_lines.append(line)
            continue

        if part_match:
            emit(current_part, current_lines)
            current_part = part_match.group(1)
            current_lines = [line]
            continue

        current_lines.append(line)

    emit(current_part, current_lines)
    return chunks


def ingest_html(input_path: Path, output_path: Path) -> list[CorpusChunk]:
    html = input_path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(html, "html.parser")
    body = soup.body
    if body is None:
        raise RuntimeError("Could not find <body> in the provided HTML file.")

    snapshot_date = parse_snapshot_date(html)
    nodes = body.find_all(["div", "table"], recursive=False)

    started = False
    current_section: str | None = None
    current_chapter: str | None = None
    last_heading_kind: str | None = None
    current_article: ArticleMeta | None = None
    article_lines: list[str] = []
    docs: list[CorpusChunk] = []

    def flush_article() -> None:
        nonlocal current_article, article_lines, docs
        if current_article is None:
            return
        source_url = str(input_path.resolve())
        if current_article.anchor_id:
            source_url += f"#{current_article.anchor_id}"
        docs.extend(
            split_article_into_chunks(
                meta=current_article,
                lines=article_lines,
                source_url=source_url,
                snapshot_date=snapshot_date,
            )
        )
        current_article = None
        article_lines = []

    for node in nodes:
        text = normalize_text(node.get_text(" ", strip=True))
        if not text:
            continue

        classes = node.get("class", [])
        is_center_bold = node.name == "div" and "s2B" in classes and "aC" in classes
        is_article_heading = node.name == "div" and "s2B" in classes and text.startswith("Статья ")

        if not started:
            if text == "ОБЩАЯ ЧАСТЬ":
                started = True
                last_heading_kind = "book"
            continue

        if text.startswith("◦") or text == "Оглавление":
            continue

        if is_article_heading:
            flush_article()
            match = ARTICLE_RE.match(text)
            if not match:
                continue
            anchor = node.find(id=True)
            current_article = ArticleMeta(
                article_number=match.group(1),
                title=match.group(2),
                section=current_section,
                chapter=current_chapter,
                anchor_id=anchor.get("id") if anchor else None,
            )
            last_heading_kind = None
            continue

        if is_center_bold:
            flush_article()
            if text in {"ОБЩАЯ ЧАСТЬ", "ОСОБЕННАЯ ЧАСТЬ"}:
                last_heading_kind = "book"
                continue
            if text.startswith("Раздел "):
                current_section = text
                last_heading_kind = "section"
                continue
            if text.startswith("Глава "):
                current_chapter = text
                last_heading_kind = "chapter"
                continue
            if last_heading_kind == "section" and current_section:
                current_section = f"{current_section} {text}"
                continue
            if last_heading_kind == "chapter" and current_chapter:
                current_chapter = f"{current_chapter} {text}"
                continue
            continue

        if current_article is None:
            continue
        if node.name == "table":
            continue
        article_lines.append(text)

    flush_article()
    save_corpus(output_path, docs)
    return docs


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Ingest the provided UKRF HTML export into docs.jsonl.")
    parser.add_argument(
        "--input",
        type=Path,
        default=settings.base_dir / "data/raw/ukrf_source.htm",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.corpus_path,
    )
    args = parser.parse_args()

    docs = ingest_html(args.input, args.output)
    print(f"Saved {len(docs)} chunks across {len({doc.article_number for doc in docs})} articles to {args.output}")


if __name__ == "__main__":
    main()
