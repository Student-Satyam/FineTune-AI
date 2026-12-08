import logging
import time
import uuid
from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from src.api.schemas import (
    ChatRequest,
    ChatResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    ModelInfoResponse,
    ReadinessResponse,
    TokenUsage,
)
from src.cache.redis_cache import ResponseCache, build_cache_key
from src.core.config import Settings, get_settings
from src.core.metrics import CACHE_EVENTS, INFERENCE_LATENCY, TOKENS_GENERATED
from src.db.repository import AuditRepository
from src.db.session import DatabaseManager
from src.llm.engine import FINANCIAL_DISCLAIMER, FinancialLLMEngine

logger = logging.getLogger("fintune_ai")

system_router = APIRouter(tags=["System"])
v1_router = APIRouter(tags=["FinTune AI v1"])


def get_engine(request: Request) -> FinancialLLMEngine:
    engine: FinancialLLMEngine | None = getattr(request.app.state, "engine", None)
    if engine is None:
        settings = get_settings()
        engine = FinancialLLMEngine(settings=settings)
        engine.load()
        request.app.state.engine = engine
    return engine


def get_cache(request: Request) -> ResponseCache:
    cache: ResponseCache | None = getattr(request.app.state, "cache", None)
    if cache is None:
        settings = get_settings()
        cache = ResponseCache(redis_url=settings.redis_url, ttl_seconds=settings.redis_ttl_seconds)
        cache.connect()
        request.app.state.cache = cache
    return cache


def get_db_session(request: Request):
    db: DatabaseManager | None = getattr(request.app.state, "db", None)
    if db is None:
        settings = get_settings()
        db = DatabaseManager(database_url=settings.database_url)
        if settings.db_auto_create:
            db.create_all_tables()
        request.app.state.db = db
    yield from db.get_session()


@system_router.get("/health", response_model=HealthResponse)
def health_check(settings: Settings = Depends(get_settings)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        environment=settings.app_env,
        model_version=settings.model_version,
    )


@system_router.get("/ready", response_model=ReadinessResponse)
def readiness_check(
    request: Request,
    settings: Settings = Depends(get_settings),
    engine: FinancialLLMEngine = Depends(get_engine),
    cache: ResponseCache = Depends(get_cache),
) -> ReadinessResponse:
    if not engine.is_ready:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=engine.load_error or "Model not ready")
    db: DatabaseManager | None = getattr(request.app.state, "db", None)
    db_ok = db.ping() if db is not None else True
    return ReadinessResponse(
        ready=True,
        backend=engine.backend,
        model_id=settings.base_model_id,
        model_version=settings.model_version,
        db_connected=db_ok,
        redis_available=cache.ping(),
        detail="Inference engine ready",
    )


@v1_router.get("/model-info", response_model=ModelInfoResponse)
def model_info(settings: Settings = Depends(get_settings)) -> ModelInfoResponse:
    return ModelInfoResponse(
        app_name=settings.app_name,
        base_model_id=settings.base_model_id,
        model_version=settings.model_version,
        fine_tuning_method="QLoRA (4-bit NF4, r=16, alpha=32)",
        dataset_source="RakeshMadasani/banking-finance-qa-dataset (cleaned v1)",
        inference_backend=settings.inference_backend,
        adapter_path=settings.adapter_path,
        max_new_tokens_default=settings.max_new_tokens_default,
        max_new_tokens_limit=settings.max_new_tokens_limit,
    )


@v1_router.post("/chat", response_model=ChatResponse)
def chat_completion(
    payload: ChatRequest,
    settings: Settings = Depends(get_settings),
    engine: FinancialLLMEngine = Depends(get_engine),
    cache: ResponseCache = Depends(get_cache),
    db_session: Session = Depends(get_db_session),
) -> ChatResponse:
    request_id = str(uuid.uuid4())
    effective_temp = settings.temperature_default if payload.temperature is None else payload.temperature
    effective_max_tokens = payload.max_new_tokens or settings.max_new_tokens_default
    cache_key = build_cache_key(
        model_version=settings.model_version,
        question=payload.question,
        context=payload.context,
        max_new_tokens=effective_max_tokens,
        temperature=effective_temp,
    )
    t0 = time.perf_counter()
    cached = None if payload.bypass_cache else cache.get_json(cache_key)
    if cached is not None:
        CACHE_EVENTS.labels(outcome="hit").inc()
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        answer = cached["answer"]
        disclaimer = cached.get("disclaimer", FINANCIAL_DISCLAIMER)
        model_id = cached.get("model_id", settings.base_model_id)
        model_version = cached.get("model_version", settings.model_version)
        backend = cached.get("backend", engine.backend)
        prompt_tokens = int(cached.get("prompt_tokens", 0))
        completion_tokens = int(cached.get("completion_tokens", 0))
        total_tokens = int(cached.get("total_tokens", 0))
        cache_hit = True
    else:
        CACHE_EVENTS.labels(outcome="miss").inc()
        try:
            gen = engine.generate(
                question=payload.question,
                context=payload.context,
                max_new_tokens=effective_max_tokens,
                temperature=effective_temp,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Unhandled error during chat generation: %s", exc)
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to generate response") from exc
        answer = gen.answer
        disclaimer = gen.disclaimer
        model_id = gen.model_id
        model_version = gen.model_version
        backend = gen.backend
        prompt_tokens = gen.prompt_tokens
        completion_tokens = gen.completion_tokens
        total_tokens = gen.total_tokens
        latency_ms = gen.latency_ms
        cache_hit = False
        INFERENCE_LATENCY.labels(backend=backend, model_version=model_version).observe(latency_ms / 1000.0)
        TOKENS_GENERATED.labels(backend=backend, model_version=model_version).inc(completion_tokens)
        cache.set_json(
            cache_key,
            {
                "answer": answer,
                "disclaimer": disclaimer,
                "model_id": model_id,
                "model_version": model_version,
                "backend": backend,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            },
        )
    try:
        repo = AuditRepository(db_session)
        repo.log_chat(
            request_id=request_id,
            model_id=model_id,
            model_version=model_version,
            backend=backend,
            question=payload.question,
            context=payload.context,
            answer=answer,
            cache_hit=cache_hit,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
        )
    except Exception as exc:
        logger.warning("Failed to persist chat audit log: %s", exc)
    return ChatResponse(
        request_id=request_id,
        answer=answer,
        disclaimer=disclaimer,
        model_id=model_id,
        model_version=model_version,
        backend=backend,
        cache_hit=cache_hit,
        latency_ms=latency_ms,
        usage=TokenUsage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, total_tokens=total_tokens),
    )


@v1_router.post("/feedback", response_model=FeedbackResponse)
def submit_feedback(payload: FeedbackRequest, db_session: Session = Depends(get_db_session)) -> FeedbackResponse:
    repo = AuditRepository(db_session)
    repo.add_feedback(request_id=payload.request_id, rating=payload.rating, comment=payload.comment)
    return FeedbackResponse(status="recorded", request_id=payload.request_id, rating=payload.rating)
