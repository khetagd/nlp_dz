from __future__ import annotations

from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from core.config import get_settings
from core.logging_utils import get_logger
from core.schemas import AskRequest, AskResponse, HealthResponse
from core.service import LegalAssistantService

settings = get_settings()
logger = get_logger("api.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(
        "Starting service",
        extra={
            "corpus_path": str(settings.corpus_path),
            "index_dir": str(settings.index_dir),
            "retrieval_backend": settings.resolved_retrieval_backend,
            "generation_mode": settings.generation_mode,
        },
    )
    app.state.service = LegalAssistantService(settings)
    logger.info("Service initialized", extra={"corpus_chunks": len(app.state.service.docs)})
    yield
    logger.info("Shutting down service")


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request, call_next):
    started = perf_counter()
    response = await call_next(request)
    latency_ms = int((perf_counter() - started) * 1000)
    logger.info(
        "HTTP request completed",
        extra={
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "latency_ms": latency_ms,
        },
    )
    return response


def get_service() -> LegalAssistantService:
    service = getattr(app.state, "service", None)
    if service is None:
        raise RuntimeError("Service is not initialized.")
    return service


@app.get("/")
def root() -> dict[str, str]:
    return {"message": settings.app_name}


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    service = get_service()
    return HealthResponse(
        status="ok",
        corpus_path=str(settings.corpus_path),
        index_dir=str(settings.index_dir),
        corpus_chunks=len(service.docs),
        retrieval_backend=settings.resolved_retrieval_backend,
        generation_mode=settings.generation_mode,
    )


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    service = get_service()
    try:
        return service.ask(request.question, request.top_k, request.history)
    except FileNotFoundError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@app.get("/article/{article_number}", response_model=AskResponse)
def get_article(article_number: str) -> AskResponse:
    service = get_service()
    return service.get_article(article_number)
