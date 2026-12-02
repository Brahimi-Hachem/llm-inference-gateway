import json

import httpx

from tests.conftest import CHAT_URL, OLLAMA_URL

OK_BODY = {
    "model": "fast-real:1b",
    "message": {"role": "assistant", "content": "Hello!"},
    "done": True,
    "prompt_eval_count": 5,
    "eval_count": 2,
}
MESSAGES = [{"role": "user", "content": "hi"}]


def test_root_endpoint_returns_200(client):
    response = client.get("/")
    assert response.status_code == 200


def test_chat_endpoint_returns_200(client, respx_mock):
    respx_mock.post(CHAT_URL).respond(json=OK_BODY)
    response = client.post("/v1/chat/completions", json={"messages": MESSAGES})
    assert response.status_code == 200
    assert response.json()["message"]["content"] == "Hello!"


def test_nickname_is_resolved_and_max_tokens_forwarded(client, respx_mock):
    route = respx_mock.post(CHAT_URL).respond(json=OK_BODY)
    client.post(
        "/v1/chat/completions",
        json={"model": "smart", "messages": MESSAGES, "max_tokens": 64},
    )
    sent = json.loads(route.calls.last.request.content)
    assert sent["model"] == "smart-real:14b"
    assert sent["stream"] is False
    assert sent["think"] is False
    assert sent["options"] == {"num_predict": 64}


def test_unknown_model_nickname_returns_400(client, respx_mock):
    route = respx_mock.post(CHAT_URL).respond(json=OK_BODY)
    response = client.post("/v1/chat/completions", json={"model": "gpt-9", "messages": MESSAGES})
    assert response.status_code == 400
    assert "Unknown model" in response.json()["detail"]
    assert not route.called


def test_empty_messages_returns_422(client):
    response = client.post("/v1/chat/completions", json={"messages": []})
    assert response.status_code == 422


def test_invalid_role_returns_422(client):
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "robot", "content": "hi"}]},
    )
    assert response.status_code == 422


def test_backend_down_returns_502(client, respx_mock):
    respx_mock.post(CHAT_URL).mock(side_effect=httpx.ConnectError("refused"))
    response = client.post("/v1/chat/completions", json={"messages": MESSAGES})
    assert response.status_code == 502
    assert response.json() == {"error": "backend unavailable"}


def test_backend_timeout_returns_504(client, respx_mock):
    respx_mock.post(CHAT_URL).mock(side_effect=httpx.ReadTimeout("slow"))
    response = client.post("/v1/chat/completions", json={"messages": MESSAGES})
    assert response.status_code == 504


def test_model_missing_on_backend_returns_503(client, respx_mock):
    respx_mock.post(CHAT_URL).respond(status_code=404, json={"error": "model not found"})
    response = client.post("/v1/chat/completions", json={"messages": MESSAGES})
    assert response.status_code == 503
    assert "model not available" in response.json()["error"]


def test_stream_returns_sse_events_and_done(client, respx_mock):
    ndjson = (
        '{"message":{"role":"assistant","content":"Hel"},"done":false}\n'
        '{"message":{"role":"assistant","content":"lo"},"done":false}\n'
        '{"done":true,"prompt_eval_count":5,"eval_count":2}\n'
    )
    route = respx_mock.post(CHAT_URL).respond(content=ndjson.encode())
    response = client.post("/v1/chat/completions", json={"messages": MESSAGES, "stream": True})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [line[6:] for line in response.text.split("\n") if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    contents = [json.loads(e)["message"]["content"] for e in events[:-1] if '"message"' in e]
    assert "".join(contents) == "Hello"
    assert json.loads(route.calls.last.request.content)["stream"] is True


def test_stream_backend_down_returns_502(client, respx_mock):
    respx_mock.post(CHAT_URL).mock(side_effect=httpx.ConnectError("refused"))
    response = client.post("/v1/chat/completions", json={"messages": MESSAGES, "stream": True})
    assert response.status_code == 502


def test_models_lists_nicknames_only(client):
    response = client.get("/v1/models")
    assert response.status_code == 200
    ids = [m["id"] for m in response.json()["data"]]
    assert ids == ["fast", "smart"]
    assert "fast-real:1b" not in response.text


def test_health_ok_when_ollama_up(client, respx_mock):
    respx_mock.get(f"{OLLAMA_URL}/api/tags").respond(json={"models": []})
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "ollama": "up"}


def test_health_503_when_ollama_down(client, respx_mock):
    respx_mock.get(f"{OLLAMA_URL}/api/tags").mock(side_effect=httpx.ConnectError("down"))
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json()["ollama"] == "down"


def test_api_key_required_when_configured(make_client, respx_mock):
    respx_mock.post(CHAT_URL).respond(json=OK_BODY)
    # Dummy keys for tests only.
    with make_client(gateway_api_keys="secret-one,secret-two") as c:  # pragma: allowlist secret
        assert c.post("/v1/chat/completions", json={"messages": MESSAGES}).status_code == 401
        bad = c.post(
            "/v1/chat/completions",
            json={"messages": MESSAGES},
            headers={"X-API-Key": "wrong"},
        )
        assert bad.status_code == 401
        ok_header = c.post(
            "/v1/chat/completions",
            json={"messages": MESSAGES},
            headers={"X-API-Key": "secret-two"},
        )
        assert ok_header.status_code == 200
        ok_bearer = c.post(
            "/v1/chat/completions",
            json={"messages": MESSAGES},
            headers={"Authorization": "Bearer secret-one"},
        )
        assert ok_bearer.status_code == 200
        # Health stays open for container health checks.
        respx_mock.get(f"{OLLAMA_URL}/api/tags").respond(json={})
        assert c.get("/health").status_code == 200


def test_rate_limit_returns_429_after_limit(make_client, respx_mock):
    respx_mock.post(CHAT_URL).respond(json=OK_BODY)
    with make_client(rate_limit_per_minute=2) as c:
        statuses = [
            c.post("/v1/chat/completions", json={"messages": MESSAGES}).status_code
            for _ in range(3)
        ]
        assert statuses == [200, 200, 429]
        limited = c.post("/v1/chat/completions", json={"messages": MESSAGES})
        assert "Retry-After" in limited.headers
