#!/bin/sh
set -eu

echo "[api] starting FastAPI container"
echo "[api] python=$(python --version 2>&1)"
echo "[api] retrieval_backend=${RETRIEVAL_BACKEND:-auto}"
echo "[api] generation_mode=$(if [ -n "${OPENAI_API_KEY:-}" ]; then echo openai; else echo extractive; fi)"
echo "[api] corpus_path=${CORPUS_PATH:-data/processed/docs.jsonl}"
echo "[api] index_dir=${INDEX_DIR:-data/index}"

exec python -m uvicorn api.main:app \
  --host 0.0.0.0 \
  --port 8000 \
  --log-level info \
  --access-log
