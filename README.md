# RAG-ассистент по Уголовному кодексу РФ

Учебный NLP-проект в формате `FastAPI + Streamlit + RAG`, который отвечает на вопросы по УК РФ только на основе загруженного корпуса закона, показывает релевантные статьи и цитаты и умеет работать как с OpenAI API, так и в локальном fallback-режиме.

Проект специально сделан максимально простым:
- без fine-tuning;
- без отдельной векторной БД;
- с локальным индексом;
- с прямым использованием приложенного HTML-файла УК РФ;
- с extractive fallback, если OpenAI API недоступен.

## Что реализовано
- ingestion корпуса из локального HTML-файла УК РФ;
- разбиение закона по статьям и частям статей;
- построение retrieval-индекса:
  - `OpenAI embeddings`, если задан `OPENAI_API_KEY`;
  - локальный `TF-IDF`, если ключа нет;
- `FastAPI` API с endpoint'ами `/ask`, `/article/{number}`, `/health`;
- `Streamlit` UI для демонстрации;
- fallback-логика:
  - прямой роутинг запросов вида `покажи статью 159`;
  - отказ на запросы про обход закона и незаконные действия;
  - extractive fallback, если LLM не используется или не вернула grounded-answer;
- логирование запросов;
- eval-набор и скрипт офлайн-оценки retrieval.

## Архитектура
```mermaid
flowchart LR
    A["Локальный HTML-снимок УК РФ"] --> B["scripts/ingest_ukrf_html.py"]
    B --> C["data/processed/docs.jsonl"]
    C --> D["scripts/build_index.py"]
    D --> E["Локальный индекс"]
    E --> F["FastAPI /ask"]
    F --> G["Retriever"]
    G --> H["OpenAI или extractive fallback"]
    H --> I["Ответ с цитатами и ссылками"]
    I --> J["Streamlit UI"]
```

## Структура проекта
```text
api/                  FastAPI сервис
app/                  Streamlit интерфейс
core/                 Конфиг, retrieval, генерация, сервисный слой
data/raw/             Локальный HTML-файл УК РФ
data/processed/       docs.jsonl и eval-набор
docs/                 Отчёт по реализации
logs/                 JSONL-логи запросов
scripts/              Ingestion, сборка индекса и оценка retrieval
tests/                Базовые unit-тесты
```

## Быстрый запуск
### 1. Установка
```bash
cd /nlp
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
cp .env.example .env
```

### 2. Положить исходный HTML в проект
В проект используется локальный HTML-снимок УК РФ. Скопируйте приложенный файл в `data/raw`:

### 3. Построить корпус
```bash
python3 scripts/ingest_ukrf_html.py
```

### 4. Построить индекс
Без ключа OpenAI будет использован локальный `TF-IDF`.

```bash
python3 scripts/build_index.py
```

### 5. Запустить API
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 6. Запустить UI
В отдельном терминале:

```bash
streamlit run app/streamlit_app.py
```

## Быстрый запуск в Docker
Если нужен самый простой разворот, лучше использовать `docker compose`: он поднимет и `FastAPI`, и `Streamlit` одной командой.

### 1. Подготовить `.env`
Минимально достаточно такого:

```env
OPENAI_API_KEY=your_key
OPENAI_CHAT_MODEL=gpt-5-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_EMBEDDING_BATCH_SIZE=16
CORPUS_PATH=data/processed/docs.jsonl
INDEX_DIR=data/index
DEFAULT_TOP_K=5
HISTORY_SIZE=4
```

Почему Docker по умолчанию запускает retrieval в `tfidf`:
- контейнеры стартуют стабильно без пересборки индекса;
- если есть `OPENAI_API_KEY`, generation всё равно сможет идти через OpenAI;
- retrieval на embeddings можно включить позже отдельной командой.

Если захотите поменять это поведение именно для Docker, задайте переменную перед запуском:

```bash
DOCKER_RETRIEVAL_BACKEND=openai docker compose up --build
```

### 2. Поднять сервисы
```bash
docker compose up --build
```

После запуска:
- API: `http://localhost:8000`
- UI: `http://localhost:8501`

Образ теперь собирается на `Python 3.10`, чтобы Docker-окружение было ближе к более стабильной и распространённой версии для Python-экосистемы.

### 3. Остановить
```bash
docker compose down
```

### 4. Смотреть логи
```bash
docker compose logs -f
```

Или по отдельности:

```bash
docker compose logs -f api
docker compose logs -f ui
```

Что будет видно в логах:
- старт контейнеров и версия Python;
- выбранный `retrieval_backend`;
- режим генерации (`openai` или `extractive`);
- пути к корпусу и индексу;
- HTTP-запросы к API с кодом ответа и latency;
- статус проверки доступности API из Streamlit.

## Docker-файлы проекта
- `Dockerfile` — общий образ для backend и UI;
- `docker-compose.yml` — orchestration двух сервисов;
- `.dockerignore` — чтобы не тащить в образ локальное окружение, кэш и секреты.
- `docker/start_api.sh` и `docker/start_ui.sh` — явные стартовые скрипты с диагностическими сообщениями.

## OpenAI retrieval в Docker
Если хотите не только generation через OpenAI, но и retrieval по embeddings, сначала убедитесь, что у ключа есть доступная квота, а затем пересоберите индекс:

```bash
docker compose run --rm api python scripts/build_index.py --backend openai
```

После этого перезапустите сервисы:

```bash
DOCKER_RETRIEVAL_BACKEND=openai docker compose up --build
```

## Работа через OpenAI API
Если хотите включить OpenAI generation и retrieval по эмбеддингам:

1. Добавьте ключ в `.env`:
```env
OPENAI_API_KEY=your_key
OPENAI_CHAT_MODEL=gpt-5-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_EMBEDDING_BATCH_SIZE=16
RETRIEVAL_BACKEND=openai
```

2. Пересоберите индекс:
```bash
python3 scripts/build_index.py --backend openai
```

Код generation использует `Responses API` через Python SDK `openai`, а embeddings строятся отдельным вызовом embeddings endpoint.

## Примеры запросов
- `покажи статью 159`
- `что считается кражей`
- `чем мошенничество отличается от кражи`
- `какая ответственность за дачу взятки`
- `что говорит УК РФ про неправомерный доступ к компьютерной информации`

## Полезные команды
```bash
make setup
make ingest-data
make build-index
make api
make ui
make test
make docker-build
make docker-up
make docker-down
```

## Оценка retrieval
После сборки индекса:

```bash
python3 scripts/evaluate_retrieval.py
```

## Ограничения MVP
- ассистент не является юридической консультацией;
- проект ожидает локальный HTML-снимок УК РФ в `data/raw/ukrf_source.htm`;
- генерация ответа через OpenAI работает только при наличии `OPENAI_API_KEY`;
- в текущей версии нет судебной практики, комментариев и других кодексов.

## Документация
- [Отчёт по реализации](/Users/khetag/Desktop/nlp/docs/implementation-report.md)
