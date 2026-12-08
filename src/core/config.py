from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "FinTune AI"
    app_env: str = "development"
    api_v1_prefix: str = "/api/v1"
    log_level: str = "INFO"

    inference_backend: str = "mock"
    base_model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    model_version: str = "v1.0.0"
    adapter_path: str = "./model_registry/v1.0.0/adapter"
    max_new_tokens_default: int = 180
    max_new_tokens_limit: int = 512
    temperature_default: float = 0.1

    database_url: str = "sqlite:///./fintune_dev.db"
    db_auto_create: bool = True
    redis_url: str = "redis://localhost:6379/0"
    redis_ttl_seconds: int = 3600

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
