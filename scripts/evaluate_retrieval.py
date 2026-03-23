from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import get_settings
from core.retrieval import load_retriever


def compute_metrics(eval_path: Path, retriever, top_k: int) -> dict[str, float]:
    rows = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    hits = 0
    reciprocal_sum = 0.0

    for row in rows:
        ranked = retriever.search(row["question"], top_k)
        article_numbers = [item.chunk.article_number for item in ranked]
        expected = row["expected_article_number"]
        if expected in article_numbers:
            hits += 1
            reciprocal_sum += 1.0 / (article_numbers.index(expected) + 1)

    total = max(1, len(rows))
    return {
        f"Recall@{top_k}": round(hits / total, 4),
        f"MRR@{top_k}": round(reciprocal_sum / total, 4),
        "questions": total,
    }


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality on demo questions.")
    parser.add_argument("--eval-path", type=Path, default=settings.base_dir / "data/processed/eval_questions.jsonl")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    retriever = load_retriever(settings)
    metrics = compute_metrics(args.eval_path, retriever, args.top_k)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
