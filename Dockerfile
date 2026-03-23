FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements.txt

COPY . .

RUN mkdir -p logs data/index data/processed
RUN chmod +x docker/start_api.sh docker/start_ui.sh

EXPOSE 8000 8501

CMD ["./docker/start_api.sh"]
