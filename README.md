# RAG-ассистент по Уголовному кодексу РФ

Учебный NLP-проект в формате `FastAPI + Streamlit + RAG`, который отвечает на вопросы по УК РФ только на основе загруженного корпуса закона. Сервис ищет релевантные статьи, показывает цитаты и умеет работать как через `OpenAI embeddings + generation`, так и в локальном fallback-режиме.

## Что реализовано
- ingestion корпуса из локального HTML-файла УК РФ;
- разбиение закона по статьям и частям статей;
- retrieval через `OpenAI embeddings` или локальный `TF-IDF`;
- `FastAPI` API с endpoint'ами `/ask`, `/article/{number}`, `/health`;
- `Streamlit` интерфейс для демонстрации;
- fallback-логика для прямого запроса статьи, небезопасных запросов и случаев, когда LLM недоступна;
- логирование запросов и простой набор тестов.

## Структура проекта
```text
api/                  FastAPI сервис
app/                  Streamlit интерфейс
core/                 Конфиг, retrieval, генерация, сервисный слой
data/raw/             Локальный HTML-файл УК РФ
data/processed/       Корпус и eval-набор
data/index/           Локальный retrieval-индекс
docs/                 Отчёт по реализации
logs/                 JSONL-логи запросов
scripts/              Ingestion, сборка индекса и оценка retrieval
tests/                Базовые unit-тесты
```

## Запуск
### 1. Установка зависимостей
```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
cp .env.example .env
```

### 2. Подготовка корпуса
В проекте используется локальный HTML-снимок УК РФ в `data/raw/ukrf_source.htm`.

Если нужно пересобрать корпус:
```bash
python3 scripts/ingest_ukrf_html.py
```

### 3. Сборка индекса
Если `OPENAI_API_KEY` задан и `RETRIEVAL_BACKEND=openai`, будет использован retrieval на embeddings. Иначе проект использует локальный `TF-IDF`.

```bash
python3 scripts/build_index.py
```

### 4. Запуск API
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Запуск UI
В отдельном терминале:

```bash
streamlit run app/streamlit_app.py
```

## Работа через OpenAI API
Минимальная конфигурация в `.env`:

```env
OPENAI_API_KEY=your_key
OPENAI_CHAT_MODEL=gpt-5-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_EMBEDDING_BATCH_SIZE=16
RETRIEVAL_BACKEND=openai
```

После изменения retrieval backend индекс нужно пересобрать:

```bash
python3 scripts/build_index.py --backend openai
```

## Примеры запросов
- `покажи статью 159`
- `что считается кражей`
- `чем мошенничество отличается от кражи`
- `какая ответственность за дачу взятки`
- `что говорит УК РФ про неправомерный доступ к компьютерной информации`

## Полезные команды
```bash
python3 -m venv .venv
make setup
make ingest-data
make build-index
make api
make ui
make test
```

## Ограничения MVP
- ассистент не является юридической консультацией;
- проект ожидает локальный HTML-снимок УК РФ в `data/raw/ukrf_source.htm`;
- генерация ответа через OpenAI работает только при наличии `OPENAI_API_KEY`;
- в текущей версии нет судебной практики, комментариев и других кодексов.

## Документация
- `docs/implementation-report.md`
