#!/bin/sh
set -eu

echo "[ui] starting Streamlit container"
echo "[ui] python=$(python --version 2>&1)"
echo "[ui] api_url=${API_URL:-http://api:8000}"

exec python -m streamlit run app/streamlit_app.py \
  --server.address 0.0.0.0 \
  --server.port 8501 \
  --logger.level info
