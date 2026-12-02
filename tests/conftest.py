import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

OLLAMA_URL = "http://ollama.test"
CHAT_URL = f"{OLLAMA_URL}/api/chat"


def make_settings(**overrides) -> Settings:
    values = {
        "ollama_base_url": OLLAMA_URL,
        "fast_model": "fast-real:1b",
        "smart_model": "smart-real:14b",
        "gateway_api_keys": "",
        "rate_limit_per_minute": 0,
        "log_level": "WARNING",
    }
    values.update(overrides)
    # _env_file=None keeps a developer's local .env from changing test results.
    return Settings(_env_file=None, **values)


@pytest.fixture
def client():
    with TestClient(create_app(make_settings())) as c:
        yield c


@pytest.fixture
def make_client():
    """Factory for clients with custom settings (auth, rate limit)."""

    def _make(**overrides):
        return TestClient(create_app(make_settings(**overrides)))

    return _make
