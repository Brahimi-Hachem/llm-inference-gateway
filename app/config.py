"""Runtime configuration, read from environment variables (or a local .env file)."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Ollama backend
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_timeout_seconds: float = Field(default=120.0, gt=0)
    ollama_connect_timeout_seconds: float = Field(default=5.0, gt=0)
    # Reasoning models (e.g. qwen3) emit hidden "thinking" tokens that eat max_tokens.
    ollama_think: bool = Field(default=False)

    # Nickname -> real Ollama model. Clients only ever send "fast" or "smart".
    fast_model: str = Field(default="llama3.2:3b")
    smart_model: str = Field(default="qwen3:14b")

    # Access control. Comma-separated keys. Empty = auth disabled (local dev only).
    gateway_api_keys: str = Field(default="")

    # Per-client limit (API key, or client IP when auth is off).
    rate_limit_per_minute: int = Field(default=60, ge=0)

    log_level: str = Field(default="INFO")

    @property
    def api_keys(self) -> frozenset[str]:
        return frozenset(k.strip() for k in self.gateway_api_keys.split(",") if k.strip())

    @property
    def model_map(self) -> dict[str, str]:
        return {"fast": self.fast_model, "smart": self.smart_model}


@lru_cache
def get_settings() -> Settings:
    return Settings()
