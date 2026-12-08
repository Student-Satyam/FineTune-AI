from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app_name: str
    environment: str
    model_version: str


class ReadinessResponse(BaseModel):
    ready: bool
    backend: str
    model_id: str
    model_version: str
    db_connected: bool
    redis_available: bool
    detail: str | None = None


class ModelInfoResponse(BaseModel):
    app_name: str
    base_model_id: str
    model_version: str
    fine_tuning_method: str
    dataset_source: str
    inference_backend: str
    adapter_path: str
    max_new_tokens_default: int
    max_new_tokens_limit: int


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=2000)
    context: str | None = Field(default=None, max_length=2000)
    max_new_tokens: int | None = Field(default=None, ge=16, le=512)
    temperature: float | None = Field(default=None, ge=0.0, le=1.0)
    bypass_cache: bool = Field(default=False)


class TokenUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatResponse(BaseModel):
    request_id: str
    answer: str
    disclaimer: str
    model_id: str
    model_version: str
    backend: str
    cache_hit: bool
    latency_ms: float
    usage: TokenUsage


class FeedbackRequest(BaseModel):
    request_id: str = Field(..., min_length=4, max_length=64)
    rating: int = Field(..., ge=-1, le=1)
    comment: str | None = Field(default=None, max_length=1000)


class FeedbackResponse(BaseModel):
    status: str
    request_id: str
    rating: int
