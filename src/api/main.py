from contextlib import asynccontextmanager
import time
from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.api.routes import system_router, v1_router
from src.cache.redis_cache import ResponseCache
from src.core.config import get_settings
from src.core.logging import setup_logging
from src.core.metrics import REQUEST_COUNT
from src.db.session import DatabaseManager
from src.llm.engine import FinancialLLMEngine


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger = setup_logging(settings.log_level)
    db = DatabaseManager(database_url=settings.database_url)
    if settings.db_auto_create:
        try:
            db.create_all_tables()
        except Exception as exc:
            logger.warning("Could not auto-create DB tables at startup: %s", exc)
    app.state.db = db
    cache = ResponseCache(redis_url=settings.redis_url, ttl_seconds=settings.redis_ttl_seconds)
    cache.connect()
    app.state.cache = cache
    engine = FinancialLLMEngine(settings=settings)
    engine.load()
    app.state.engine = engine
    logger.info("Started %s API (env=%s, backend=%s, version=%s, redis=%s)", settings.app_name, settings.app_env, settings.inference_backend, settings.model_version, cache.available)
    yield
    logger.info("Shutting down %s API", settings.app_name)


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, version="1.0.0", description="Domain-specific Financial & Banking LLM Fine-Tuning & Serving API", lifespan=lifespan)

    @app.middleware("http")
    async def prometheus_middleware(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        duration = round((time.perf_counter() - start) * 1000, 2)
        endpoint = request.url.path
        if endpoint != "/metrics":
            REQUEST_COUNT.labels(method=request.method, endpoint=endpoint, status_code=str(response.status_code)).inc()
        response.headers["X-Process-Time-Ms"] = str(duration)
        return response

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    app.include_router(system_router)
    app.include_router(v1_router, prefix=settings.api_v1_prefix)
    return app


app = create_app()
