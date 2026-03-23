from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import get_settings
from core.retrieval import build_index


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Build retrieval index for the UKRF assistant.")
    parser.add_argument("--docs", type=Path, default=settings.corpus_path)
    parser.add_argument("--index-dir", type=Path, default=settings.index_dir)
    parser.add_argument("--backend", choices=["auto", "tfidf", "openai"], default=settings.retrieval_backend)
    args = parser.parse_args()

    dynamic_settings = settings.__class__(
        app_name=settings.app_name,
        base_dir=settings.base_dir,
        corpus_path=args.docs,
        index_dir=args.index_dir,
        log_path=settings.log_path,
        default_top_k=settings.default_top_k,
        history_size=settings.history_size,
        retrieval_backend=args.backend,
        openai_api_key=settings.openai_api_key,
        openai_chat_model=settings.openai_chat_model,
        openai_embedding_model=settings.openai_embedding_model,
        openai_embedding_batch_size=settings.openai_embedding_batch_size,
    )
    metadata = build_index(dynamic_settings)
    print(metadata)


if __name__ == "__main__":
    main()
