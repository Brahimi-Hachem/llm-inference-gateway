"""Adapter around the Ollama HTTP API. Nothing else in the app talks to Ollama directly."""

import httpx


class BackendError(Exception):
    """Base error for backend failures. Carries the HTTP status the gateway should return."""

    status_code = 502
    message = "backend error"

    def __init__(self, message: str | None = None):
        super().__init__(message or self.message)
        self.message = message or self.message


class BackendUnavailable(BackendError):
    status_code = 502
    message = "backend unavailable"


class BackendTimeout(BackendError):
    status_code = 504
    message = "backend timed out"


class BackendModelMissing(BackendError):
    status_code = 503
    message = "model not available on backend"


class OllamaClient:
    def __init__(self, base_url: str, timeout: float, connect_timeout: float, think: bool = False):
        self._base_url = base_url.rstrip("/")
        self._think = think
        self._timeout = httpx.Timeout(timeout, connect=connect_timeout)
        self._client: httpx.AsyncClient | None = None

    async def start(self) -> None:
        self._client = httpx.AsyncClient(timeout=self._timeout)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError("OllamaClient used before start()")
        return self._client

    def _chat_request(self, model: str, messages: list[dict], max_tokens: int, stream: bool):
        return self.client.build_request(
            "POST",
            f"{self._base_url}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": stream,
                "think": self._think,
                "options": {"num_predict": max_tokens},
            },
        )

    @staticmethod
    def _check_status(response: httpx.Response) -> None:
        if response.status_code == 200:
            return
        # Log the status only. Never the body, which can echo prompt content.
        if response.status_code == 404:
            raise BackendModelMissing()
        raise BackendError(f"backend returned HTTP {response.status_code}")

    async def chat(self, model: str, messages: list[dict], max_tokens: int) -> dict:
        request = self._chat_request(model, messages, max_tokens, stream=False)
        try:
            response = await self.client.send(request)
        except httpx.TimeoutException as exc:
            raise BackendTimeout() from exc
        except httpx.HTTPError as exc:
            raise BackendUnavailable() from exc
        self._check_status(response)
        return response.json()

    async def open_chat_stream(
        self, model: str, messages: list[dict], max_tokens: int
    ) -> httpx.Response:
        """Opens a streaming response. The caller must close it (aclose)."""
        request = self._chat_request(model, messages, max_tokens, stream=True)
        try:
            response = await self.client.send(request, stream=True)
        except httpx.TimeoutException as exc:
            raise BackendTimeout() from exc
        except httpx.HTTPError as exc:
            raise BackendUnavailable() from exc
        if response.status_code != 200:
            await response.aclose()
            self._check_status(response)
        return response

    async def is_healthy(self) -> bool:
        try:
            response = await self.client.get(f"{self._base_url}/api/tags", timeout=3.0)
        except httpx.HTTPError:
            return False
        return response.status_code == 200
