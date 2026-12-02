# LLM Inference Gateway

[![CI](https://github.com/Brahimi-Hachem/llm-inference-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/Brahimi-Hachem/llm-inference-gateway/actions/workflows/ci.yml)

A small FastAPI gateway in front of a local [Ollama](https://ollama.com) server. Clients send
OpenAI-style chat requests with a model nickname (`fast` or `smart`). The gateway maps the nickname
to a real model, checks the API key, applies a per-client rate limit, streams tokens over SSE,
and writes one structured log line per request.

## Problem and why

Apps should not hard-code model names, and a local model server should not be exposed to the
network without checks. This gateway puts a thin, tested layer between the two:

- **Stable API, swappable models.** Clients use `fast` / `smart`. Changing the model is a config change.
- **Predictable failures.** Ollama down gives `502`, timeout gives `504`, a missing model gives `503`.
  Errors never leak the backend response body.
- **Operability.** Health endpoint, JSON access logs (latency, model, token counts), Docker image.

## Architecture

```mermaid
flowchart LR
    C["Client<br/>(curl, app, SDK)"] -->|"JSON or SSE"| G["FastAPI gateway"]
    G --> A["API-key check<br/>(optional)"]
    A --> R["Sliding-window<br/>rate limit"]
    R --> N["Nickname router<br/>fast / smart"]
    N --> B["Ollama adapter<br/>httpx, timeouts"]
    B -->|"POST /api/chat"| O[("Ollama")]
    G -. "one JSON line per request" .-> L["Access log<br/>latency, tokens"]
```

| Module | Role |
| --- | --- |
| `app/main.py` | Routes, streaming relay, error mapping |
| `app/backends.py` | The only code that talks to Ollama (`chat`, `open_chat_stream`, `is_healthy`) |
| `app/auth.py` | API-key dependency (constant-time comparison) |
| `app/ratelimit.py` | In-memory sliding-window limiter |
| `app/config.py` | Settings from environment variables or `.env` |
| `app/models.py` | Request validation (roles, message size, `max_tokens` range) |
| `app/logging_utils.py` | JSON access log; key is hashed, prompts are never logged |

## Endpoints

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| GET | `/` | no | Liveness message |
| GET | `/health` | no | `200` if Ollama answers, `503` if not |
| GET | `/v1/models` | yes | Lists the nicknames `fast` and `smart` |
| POST | `/v1/chat/completions` | yes | Chat. Set `"stream": true` for SSE |

Request body:

```json
{
  "model": "fast",
  "messages": [{"role": "user", "content": "Say hi in 3 words"}],
  "max_tokens": 128,
  "stream": false
}
```

Auth header: `X-API-Key: <key>` or `Authorization: Bearer <key>`. Keys are set with `GATEWAY_API_KEYS`.

Errors: `400` unknown model nickname, `401` missing or wrong key, `422` invalid body,
`429` rate limit (with `Retry-After`), `502` backend unavailable or interrupted, `503` model not
pulled in Ollama, `504` backend timeout.

## How to run

### Local, with Ollama on your machine

```bash
# 1. Pull the models the config points to
ollama pull llama3.2:3b
ollama pull qwen3:14b

# 2. Install (Windows PowerShell, Python 3.12)
.\tasks.ps1 setup                   # creates .venv, installs requirements-dev.txt

# 3. Test (ruff + pytest, mocked Ollama)
.\tasks.ps1 test

# 4. Start on port 8000 (creates .env from .env.example if missing)
.\tasks.ps1 run
```

Without PowerShell, the same steps are: `python3.12 -m venv .venv`, activate it,
`pip install -r requirements-dev.txt`, `ruff check . && pytest -q`,
`uvicorn app.main:app --port 8000`.

Try it:

```bash
curl -s http://localhost:8000/health
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"fast","messages":[{"role":"user","content":"Reply with: pong"}]}'

# Streaming (SSE)
curl -N http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"smart","stream":true,"messages":[{"role":"user","content":"Count to 5"}]}'
```

### Docker (gateway + Ollama)

```bash
cp .env.example .env
docker compose up --build
# Pull models into the Ollama container once:
docker compose exec ollama ollama pull qwen3:14b
```

Inside Compose the gateway reaches Ollama at `http://ollama:11434`. The GPU reservation in
`docker-compose.yml` is optional; remove it to run on CPU.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `OLLAMA_TIMEOUT_SECONDS` | `120` | Read timeout per backend call |
| `OLLAMA_CONNECT_TIMEOUT_SECONDS` | `5` | Connect timeout |
| `FAST_MODEL` | `llama3.2:3b` | Real model behind `fast` |
| `SMART_MODEL` | `qwen3:14b` | Real model behind `smart` |
| `OLLAMA_THINK` | `false` | Let reasoning models think (hidden tokens count against `max_tokens`) |
| `GATEWAY_API_KEYS` | empty | Comma-separated keys. Empty disables auth (local use only) |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per key, or per client IP when auth is off. `0` = unlimited |
| `LOG_LEVEL` | `INFO` | Python log level |

Generate a key: `python -c "import secrets; print(secrets.token_urlsafe(32))"`.

## Logs

One JSON object per request, no prompt or response text:

```json
{"event":"request","request_id":"769e7108e1a3","route":"/v1/chat/completions","client":"e8ef2fda2434","nickname":"fast","stream":false,"model":"qwen3:14b","status":200,"latency_ms":284,"prompt_tokens":23,"completion_tokens":2}
```

`client` is a SHA-256 prefix of the API key (or of the client IP when auth is off), so logs can
group requests per client without storing the key.

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

The 16 tests mock Ollama with [respx](https://github.com/lundberg/respx), so they run without a
GPU or a running Ollama. They cover routing, `max_tokens` forwarding, validation, the 400 / 401 /
422 / 429 / 502 / 503 / 504 paths, SSE streaming, health, and rate limiting.

Live smoke test (one run, local Ollama, `qwen3:14b`): `/health` returned `up`, non-streaming
`fast` returned `pong` (284 ms after the model was loaded; about 15 s on the first cold call),
streaming `smart` relayed NDJSON as SSE and ended with `[DONE]`, an unknown nickname returned 400,
and a request without a key returned 401.

## Project structure

```
app/            gateway code (see the module table above)
tests/          pytest suite with mocked Ollama
.github/        CI: ruff, pytest, Docker build
Dockerfile
docker-compose.yml
.env.example    all settings, no secrets
```

## Limits

- **Rate limit is per process.** With several workers or replicas, each keeps its own counters.
  Use Redis or a gateway in front for a real deployment.
- **Auth is a static key list.** No key rotation, no per-key quotas, no users.
- **Not an OpenAI clone.** The response for non-streaming calls is Ollama's native JSON
  (`message.content`, `eval_count`, ...). The stream is NDJSON relayed as SSE, not OpenAI chunks.
- **No TLS.** Put it behind a reverse proxy (Caddy, nginx) for public use.
- **Token counts** come from Ollama and are missing if the backend omits them.
- **Single backend.** One Ollama server; no load balancing or failover.

## Next steps

- Return OpenAI-compatible response objects (`choices[0].message`) so standard SDKs work unchanged.
- Route by prompt length (`fast` for short prompts, `smart` for long ones) inside the gateway.
- Move rate-limit state to Redis; expose Prometheus metrics for latency and token counts.
- Add a RAG backend (`rag-local-docs-ollama`) that calls this gateway as its model server.

## Licence

MIT, see LICENSE.

Built with AI assistance; design, review and final decisions by Hachem Brahimi.

## About this project

I built this because I wanted a free alternative to paid LLM providers, running open-source models on my own machine. Calling Ollama directly works for one script, but as soon as several tools use the same models you want one place that handles authentication, rate limits, logging, streaming and model choice, so the apps stay simple and the models can be swapped without touching them. The hardest part was designing and building the API itself. Next I want to add response caching, conversation memory and context management, and a usage dashboard.
