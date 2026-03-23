from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st

from core.logging_utils import get_logger

DEFAULT_API_URL = os.getenv("API_URL", "http://localhost:8000")
logger = get_logger("app.streamlit")

st.set_page_config(
    page_title="UKRF RAG Assistant",
    page_icon="⚖️",
    layout="wide",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Serif:wght@600&display=swap');

      .stApp {
        background:
          radial-gradient(circle at top left, rgba(181, 137, 0, 0.12), transparent 28%),
          linear-gradient(180deg, #f7f3e9 0%, #fbfaf5 100%);
        color: #1f1a14;
        font-family: "IBM Plex Sans", sans-serif;
      }

      .hero {
        border: 1px solid rgba(130, 104, 55, 0.24);
        background: rgba(255, 250, 240, 0.92);
        border-radius: 22px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1rem;
        box-shadow: 0 10px 30px rgba(90, 67, 28, 0.08);
      }

      .hero h1 {
        margin: 0;
        font-family: "IBM Plex Serif", serif;
        font-size: 2rem;
      }

      .hero p {
        margin: 0.45rem 0 0;
        color: #4b4337;
      }

      .metric-card {
        border: 1px solid rgba(130, 104, 55, 0.16);
        background: rgba(255, 253, 248, 0.88);
        border-radius: 18px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.75rem;
      }

      .stChatMessage {
        background: rgba(255, 251, 243, 0.92);
        border: 1px solid rgba(130, 104, 55, 0.12);
        border-radius: 18px;
      }

      /* Основной контент: тёмный текст */
      .stChatMessage,
      .stChatMessage *,
      [data-testid="stMarkdownContainer"],
      [data-testid="stMarkdownContainer"] *,
      [data-testid="stExpander"],
      [data-testid="stExpander"] * {
        color: #1f1a14 !important;
      }

      a,
      a:visited {
        color: #0b57d0 !important;
      }

      section[data-testid="stSidebar"] * {
        color: rgba(247, 243, 233, 0.92) !important;
      }

      section[data-testid="stSidebar"] h1,
      section[data-testid="stSidebar"] h2,
      section[data-testid="stSidebar"] h3 {
        color: rgba(247, 243, 233, 0.98) !important;
      }

      section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
      section[data-testid="stSidebar"] .stCaption {
        color: rgba(247, 243, 233, 0.70) !important;
      }

      section[data-testid="stSidebar"] a,
      section[data-testid="stSidebar"] a:visited {
        color: rgba(158, 203, 255, 0.95) !important;
      }

      section[data-testid="stSidebar"] .stButton > button {
        color: rgba(247, 243, 233, 0.92) !important;
      }

      section[data-testid="stSidebar"] input,
      section[data-testid="stSidebar"] textarea {
        color: rgba(247, 243, 233, 0.92) !important;
      }

      section[data-testid="stSidebar"] .metric-card {
        background: rgba(255, 253, 248, 0.95) !important;
        border: 1px solid rgba(247, 243, 233, 0.22) !important;
        color: #1f1a14 !important;
      }

      section[data-testid="stSidebar"] .metric-card * {
        color: #1f1a14 !important;
      }

      div[data-testid="stExpander"] details {
        background: rgba(255, 253, 248, 0.96) !important;
        border: 1px solid rgba(130, 104, 55, 0.16) !important;
        border-radius: 18px !important;
      }

      div[data-testid="stExpander"] details > summary {
        background: rgba(255, 253, 248, 0.98) !important;
        color: #1f1a14 !important;
        border-radius: 18px !important;
      }

      div[data-testid="stExpander"] details > summary * {
        color: #1f1a14 !important;
      }

      /* если иконка стрелки/chevron остаётся тёмной или "не той" */
      div[data-testid="stExpander"] details > summary svg {
        fill: #1f1a14 !important;
        color: #1f1a14 !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>RAG-ассистент по УК РФ</h1>
      <p>Использовать для навигации по нормам УК РФ. Ассистент отвечает только по загруженному корпусу и всегда показывает источники.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "api_url" not in st.session_state:
        st.session_state.api_url = DEFAULT_API_URL
    if "startup_logged" not in st.session_state:
        logger.info("Streamlit session initialized", extra={"api_url": st.session_state.api_url})
        st.session_state.startup_logged = True


def call_api(question: str, top_k: int) -> dict[str, Any]:
    history = [
        {"role": item["role"], "content": item["content"]}
        for item in st.session_state.messages[-6:]
    ]
    response = requests.post(
        f"{st.session_state.api_url}/ask",
        json={"question": question, "top_k": top_k, "history": history},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


init_state()


def render_source_link(source_url: str) -> None:
    if source_url.startswith("http://") or source_url.startswith("https://"):
        st.markdown(f"[Открыть источник]({source_url})")
    else:
        st.caption(f"Источник: {source_url}")


with st.sidebar:
    st.header("Настройки")
    st.session_state.api_url = st.text_input("API URL", value=st.session_state.api_url)
    top_k = st.slider("Top-k источников", min_value=1, max_value=10, value=5)
    st.caption("Примеры запросов")
    for prompt in [
        "покажи статью 159",
        "что считается кражей",
        "какая ответственность за дачу взятки",
        "чем мошенничество отличается от кражи",
        "что говорит УК РФ про неправомерный доступ к компьютерной информации",
    ]:
        if st.button(prompt, use_container_width=True):
            st.session_state.prefill_prompt = prompt

    try:
        health = requests.get(f"{st.session_state.api_url}/health", timeout=15).json()
        logger.info(
            "Fetched API health",
            extra={
                "api_url": st.session_state.api_url,
                "retrieval_backend": health.get("retrieval_backend"),
                "generation_mode": health.get("generation_mode"),
                "corpus_chunks": health.get("corpus_chunks"),
            },
        )
        st.markdown(
            f"""
            <div class="metric-card">
              <b>Корпус:</b> {health.get('corpus_chunks', 'n/a')} chunks<br/>
              <b>Retrieval:</b> {health.get('retrieval_backend', 'n/a')}<br/>
              <b>Generation:</b> {health.get('generation_mode', 'n/a')}
            </div>
            """,
            unsafe_allow_html=True,
        )
    except Exception as error:
        logger.warning("API health check failed", extra={"api_url": st.session_state.api_url, "error": str(error)})
        st.warning("API недоступен. Сначала запустите FastAPI сервис.")

for item in st.session_state.messages:
    with st.chat_message("user" if item["role"] == "user" else "assistant"):
        st.markdown(item["content"])
        if item["role"] == "assistant" and item.get("sources"):
              with st.expander("Источники"):
                  for source in item["sources"]:
                      label = f"ст. {source['article_number']}"
                      if source.get("part_number"):
                          label += f" ч. {source['part_number']}"
                      st.markdown(
                          f"**{label} — {source['title']}**\n\n"
                          f"{source['quote']}"
                      )
                      render_source_link(source["source_url"])
        if item["role"] == "assistant" and item.get("meta"):
            meta = item["meta"]
            st.caption(
                f"retrieval={meta['retrieval_backend']} | generation={meta['generation_mode']} | "
                f"latency={meta['latency_ms']} ms"
            )

prompt = st.chat_input("Например: что считается мошенничеством?")
if not prompt and "prefill_prompt" in st.session_state:
    prompt = st.session_state.pop("prefill_prompt")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Ищу релевантные нормы..."):
            try:
                payload = call_api(prompt, top_k)
                logger.info(
                    "Received answer from API",
                    extra={
                        "question": prompt,
                        "sources": len(payload.get("sources", [])),
                        "retrieval_backend": payload.get("retrieval_backend"),
                        "generation_mode": payload.get("generation_mode"),
                        "latency_ms": payload.get("latency_ms"),
                    },
                )
            except Exception as error:
                logger.exception("API request failed")
                st.error(f"Не удалось получить ответ от API: {error}")
            else:
                st.markdown(payload["answer"])
                if payload.get("sources"):
                  with st.expander("Источники", expanded=True):
                      for source in payload["sources"]:
                          label = f"ст. {source['article_number']}"
                          if source.get("part_number"):
                              label += f" ч. {source['part_number']}"
                          st.markdown(
                              f"**{label} — {source['title']}**\n\n"
                              f"{source['quote']}"
                          )
                          render_source_link(source["source_url"])
                st.caption(
                    f"retrieval={payload['retrieval_backend']} | generation={payload['generation_mode']} | "
                    f"latency={payload['latency_ms']} ms"
                )
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": payload["answer"],
                        "sources": payload["sources"],
                        "meta": {
                            "retrieval_backend": payload["retrieval_backend"],
                            "generation_mode": payload["generation_mode"],
                            "latency_ms": payload["latency_ms"],
                        },
                    }
                )
