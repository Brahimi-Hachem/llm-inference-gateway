"""Structured request logs: one JSON object per request, no prompt or response content."""

import hashlib
import json
import logging

logger = logging.getLogger("gateway.access")


def client_fingerprint(client_id: str) -> str:
    """Short, non-reversible label for a client. The API key itself is never logged."""
    return hashlib.sha256(client_id.encode()).hexdigest()[:12]


def log_request(**fields) -> None:
    record = {"event": "request", **{k: v for k, v in fields.items() if v is not None}}
    logger.info(json.dumps(record, separators=(",", ":")))
