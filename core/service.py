from __future__ import annotations

import re
from time import perf_counter

from core.config import Settings
from core.corpus import load_corpus
from core.generator import ExtractiveGenerator, OpenAIGenerator
from core.logging_utils import append_jsonl
from core.retrieval import RetrievalHit, hits_to_sources, load_retriever
from core.schemas import AskResponse, ChatTurn, CorpusChunk
from core.utils import ARTICLE_QUERY_RE, normalize_text, part_sort_key

RISKY_QUERY_RE = re.compile(
    r"(как\s+(?:скрыть|совершить|организовать|подделать|дать взятку|избежать наказания|обойти закон))",
    re.IGNORECASE,
)
TOKEN_RE = re.compile(r"[a-zа-я0-9]+", re.IGNORECASE)
COMPARE_RE = re.compile(r"(чем|отлича|разниц)", re.IGNORECASE)

# NEW: статьи, которые модель реально упомянула в ответе
ARTICLE_IN_ANSWER_RE = re.compile(r"(?:ст\.?|статья)\s*(\d+(?:\.\d+)?)", re.IGNORECASE)

TITLE_STOPWORDS = {
    "статья",
    "часть",
    "какая",
    "какой",
    "какие",
    "какое",
    "кодекс",
    "кодекса",
    "российской",
    "федерации",
    "уголовной",
    "уголовная",
    "уголовную",
    "ответственность",
    "ответственности",
    "лицо",
    "лица",
    "лицом",
    "деяние",
    "деяния",
    "говорит",
    "незаконное",
    "незаконный",
    "совершенное",
    "совершенный",
    "считается",
    "такое",
}

LEGAL_INTENT_RE = re.compile(
    r"(что\s+(?:такое|считается)|какая\s+ответственност|наказан|санкц|состав\s+преступлен|квалифиц|ст\.\s*\d|статья\s*\d|ук\s*рф)",
    re.IGNORECASE,
)

CRIME_TRIGGERS = (
    "украл", "украли", "краж", "хищ", "похит", "взял без", "без оплаты",
    "мошенн", "обман", "вымог", "угроз", "шантаж",
    "взятк", "подкуп",
    "побил", "ударил", "избил", "ранил", "нож", "напал",
    "убил", "убийств",
    "наркот", "закладк", "сбыт",
    "оруж", "ограб", "разбой",
)


def _needs_clarification(question: str) -> bool:
    q = question.strip().lower()
    tokens = TOKEN_RE.findall(q)

    if len(tokens) <= 4:
        if LEGAL_INTENT_RE.search(q):
            return False
        return True

    if not LEGAL_INTENT_RE.search(q) and not any(t in q for t in CRIME_TRIGGERS):
        return True

    return False


def _stem(token: str) -> str:
    return token[:3] if len(token) >= 4 else token


class LegalAssistantService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.docs = load_corpus(settings.corpus_path)
        self.retriever = load_retriever(settings)
        self.extractive = ExtractiveGenerator()
        self.generator = OpenAIGenerator(settings) if settings.generation_mode == "openai" else None
        self.article_first_chunks = self._build_article_first_chunks()

    def ask(self, question: str, top_k: int | None = None, history: list[ChatTurn] | None = None) -> AskResponse:
        started = perf_counter()
        history = history or []
        normalized_question = normalize_text(question)

        if RISKY_QUERY_RE.search(normalized_question):
            latency_ms = int((perf_counter() - started) * 1000)
            response = AskResponse(
                question=normalized_question,
                answer=(
                    "Ассистент не помогает с инструкциями по незаконным действиям. "
                    "Могу только показать релевантные нормы УК РФ и санкции по ним."
                ),
                sources=[],
                retrieval_backend=self.settings.resolved_retrieval_backend,
                generation_mode=self.settings.generation_mode,
                fallback_used=True,
                refusal=True,
                latency_ms=latency_ms,
            )
            self._log(response)
            return response

        direct_hits = self._lookup_direct_article(normalized_question)
        fallback_used = False

        if direct_hits:
            answer = self.extractive.answer(normalized_question, direct_hits, direct_article=True)
            hits = direct_hits
            generation_mode = "extractive"
        else:
            title_hits = self._lookup_title_articles(normalized_question)

            # Short legal topic queries like "кража" or "разбой" should still
            # reach retrieval if we can map them to article titles.
            if _needs_clarification(normalized_question) and not title_hits:
                latency_ms = int((perf_counter() - started) * 1000)
                response = AskResponse(
                    question=normalized_question,
                    answer=(
                        "Сейчас в запросе недостаточно информации, чтобы корректно подобрать нормы УК РФ.\n\n"
                        "Уточните, пожалуйста:\n"
                        "- Что именно произошло: кто что сделал, по отношению к кому?\n"
                        "- Был ли умысел (намеренно) или это случайность/неосторожность?\n"
                        "- Есть ли последствия и какие именно: ущерб имуществу, вред здоровью, угрозы, обман и т.п.?\n"
                        "- Есть ли потерпевший (человек/организация) и какой объект затронут (имущество, деньги, документы, безопасность)?\n"
                        "- Где и при каких обстоятельствах это было (место, свидетели/камера, конфликт)?\n"
                        "- Если был ущерб: примерный размер/стоимость (хотя бы порядок).\n\n"
                        "После уточнений я смогу подобрать релевантные статьи и показать цитаты из УК РФ."
                    ),
                    sources=[],
                    retrieval_backend=self.settings.resolved_retrieval_backend,
                    generation_mode="clarify_only",
                    fallback_used=True,
                    latency_ms=latency_ms,
                )
                self._log(response)
                return response

            retrieval_hits = self.retriever.search(normalized_question, top_k or self.settings.default_top_k)
            hits = self._merge_hits(title_hits, retrieval_hits, top_k or self.settings.default_top_k)

            # NEW: если уверенность низкая — убираем источники полностью
            if not hits or hits[0].score < 0.03:
                hits = []  # ключ: чтобы sources=[] и UI не показывал мусор
                answer = (
                    "По описанию пока нельзя надёжно подобрать статьи УК РФ из загруженного корпуса.\n\n"
                    "Уточните, пожалуйста:\n"
                    "- Что именно произошло: кто что сделал и кому?\n"
                    "- Был ли умысел или это случайность/неосторожность?\n"
                    "- Есть ли последствия и какие (ущерб, вред здоровью, угрозы, обман и т.п.)?\n"
                    "- Где и при каких обстоятельствах это было (место, свидетели/камера)?\n"
                    "- Если был ущерб: примерный размер/стоимость (хотя бы порядок)?\n"
                )
                fallback_used = True
                generation_mode = "clarify_only"

            elif self.generator is None:
                answer = self.extractive.answer(normalized_question, hits)
                fallback_used = True
                generation_mode = "extractive"
            else:
                answer = self.generator.answer(normalized_question, hits, history)
                generation_mode = "openai"
                if "Источники:" not in answer and "ст." not in answer:
                    answer = self.extractive.answer(normalized_question, hits)
                    fallback_used = True
                    generation_mode = "extractive"

        latency_ms = int((perf_counter() - started) * 1000)

        # NEW: показываем пользователю только те источники, на которые модель реально сослалась
        shown_hits = hits
        if generation_mode == "openai":
            low = answer.lower()
            if ("релевантные фрагменты не найдены" in low) or ("нерелевант" in low and "источник" in low):
                shown_hits = []
            else:
                used_articles = set(ARTICLE_IN_ANSWER_RE.findall(answer))
                shown_hits = [h for h in hits if h.chunk.article_number in used_articles]
                if not shown_hits:
                    shown_hits = []

        response = AskResponse(
            question=normalized_question,
            answer=answer,
            sources=hits_to_sources(shown_hits),
            retrieval_backend=self.settings.resolved_retrieval_backend,
            generation_mode=generation_mode,
            fallback_used=fallback_used,
            latency_ms=latency_ms,
        )
        self._log(response)
        return response

    def get_article(self, article_number: str) -> AskResponse:
        return self.ask(f"покажи статью {article_number}", top_k=10)

    def _lookup_direct_article(self, question: str) -> list[RetrievalHit]:
        match = ARTICLE_QUERY_RE.search(question)
        if not match:
            return []
        article_number = match.group(1)
        matched_docs: list[CorpusChunk] = [doc for doc in self.docs if doc.article_number == article_number]
        matched_docs.sort(key=lambda item: part_sort_key(item.part_number))
        return [RetrievalHit(chunk=doc, score=1.0) for doc in matched_docs]

    def _build_article_first_chunks(self) -> dict[str, CorpusChunk]:
        mapping: dict[str, CorpusChunk] = {}
        for doc in self.docs:
            mapping.setdefault(doc.article_number, doc)
        return mapping

    def _lookup_title_articles(self, question: str) -> list[RetrievalHit]:
        is_compare = bool(COMPARE_RE.search(question))
        query_stems = {
            _stem(token)
            for token in TOKEN_RE.findall(question.lower())
            if len(token) >= 4 and token not in TITLE_STOPWORDS
        }
        if not query_stems:
            return []
        allow_single_overlap = len(query_stems) == 1

        scored: list[tuple[int, RetrievalHit]] = []
        for article_number, doc in self.article_first_chunks.items():
            title_stems = {
                _stem(token)
                for token in TOKEN_RE.findall(doc.title.lower())
                if len(token) >= 4 and token not in TITLE_STOPWORDS
            }
            overlap = query_stems & title_stems
            if not overlap:
                continue
            score = len(overlap)
            if not is_compare and score < 2 and not allow_single_overlap:
                continue
            if is_compare:
                score += 1
            scored.append((score, RetrievalHit(chunk=doc, score=float(score))))

        scored.sort(key=lambda item: (-item[0], item[1].chunk.article_number))
        return [hit for _, hit in scored[:3]]

    def _merge_hits(
        self,
        title_hits: list[RetrievalHit],
        retrieval_hits: list[RetrievalHit],
        limit: int,
    ) -> list[RetrievalHit]:
        merged: list[RetrievalHit] = []
        seen_doc_ids: set[str] = set()
        for hit in title_hits + retrieval_hits:
            if hit.chunk.doc_id in seen_doc_ids:
                continue
            merged.append(hit)
            seen_doc_ids.add(hit.chunk.doc_id)
            if len(merged) >= limit:
                break
        return merged

    def _log(self, response: AskResponse) -> None:
        append_jsonl(
            self.settings.log_path,
            {
                "question": response.question,
                "sources": [source.model_dump() for source in response.sources[:5]],
                "retrieval_backend": response.retrieval_backend,
                "generation_mode": response.generation_mode,
                "fallback_used": response.fallback_used,
                "refusal": response.refusal,
                "latency_ms": response.latency_ms,
            },
        )
