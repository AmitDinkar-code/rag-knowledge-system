"""Structured JSON logging with request-ID propagation.

Logs are the only record of what evidence produced which answer, so they are
emitted as one JSON object per line: greppable, and loadable by the grounding
evaluation without a parser. A redaction pass runs on every record because
query text is user-supplied and may contain a credential pasted by mistake --
the point is to avoid the obvious own-goal of writing secrets to disk, not to
claim comprehensive DLP.
"""
from __future__ import annotations

import contextvars
import json
import logging
import pathlib
import re
import sys
import time
import uuid

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id", default="-")

_REDACTIONS = [
    (re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9\-._~+/]{12,}=*"), r"\1 [REDACTED]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]+"),
     "[REDACTED_JWT]"),
    (re.compile(r"(?i)\b(api[_-]?key|secret|password|passwd|token)\s*[=:]\s*\S+"),
     r"\1=[REDACTED]"),
    (re.compile(r"\b(sk-[A-Za-z0-9]{16,})\b"), "[REDACTED_KEY]"),
]


def redact(text: str) -> str:
    if not text:
        return text
    for pattern, repl in _REDACTIONS:
        text = pattern.sub(repl, text)
    return text


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "request_id": request_id_var.get(),
            "message": redact(record.getMessage()),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        for key, value in getattr(record, "extra_fields", {}).items():
            payload[key] = value
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", log_dir: pathlib.Path | None = None) -> None:
    root = logging.getLogger()
    root.setLevel(level)
    for h in list(root.handlers):
        root.removeHandler(h)
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(JsonFormatter())
    root.addHandler(stream)
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_dir / "ragkb.log")
        fh.setFormatter(JsonFormatter())
        root.addHandler(fh)
    logging.getLogger("transformers").setLevel(logging.ERROR)


def new_request_id() -> str:
    rid = uuid.uuid4().hex[:12]
    request_id_var.set(rid)
    return rid


class QueryLogger:
    """Append-only JSONL record of every answered query and its evidence."""

    def __init__(self, path: pathlib.Path):
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: dict) -> None:
        safe = dict(record)
        if "question" in safe:
            safe["question"] = redact(str(safe["question"]))
        if "answer" in safe:
            safe["answer"] = redact(str(safe["answer"]))
        safe["logged_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(self.path, "a") as f:
            f.write(json.dumps(safe, default=str) + "\n")
