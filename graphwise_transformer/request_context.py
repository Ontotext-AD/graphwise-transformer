"""Request ID propagation and the log format that shows it.

The request ID comes from the ``x-request-id`` gRPC metadata key (the gRPC
form of the ``X-Request-ID`` HTTP header). It is kept in a context variable,
so log lines written while serving a request carry it as ``%(request_id)s``.
"""

from __future__ import annotations

import contextvars
import logging
import re
import sys
import time
import uuid
from collections.abc import Iterable

REQUEST_ID_METADATA_KEY = "x-request-id"
NO_REQUEST_ID = "-"
MAX_JOINED_REQUEST_IDS = 8

# ISO 8601 UTC timestamps, e.g. 2026-12-03T10:15:42.123Z.
LOG_FORMAT = "%(asctime)s.%(msecs)03dZ %(levelname)s [%(request_id)s] %(name)s: %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"

# Usual ID shapes (UUIDs, hex, dotted/colon-separated trace IDs). Anything
# else is replaced, so client input cannot forge log lines.
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._:\-]{1,128}$")

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id", default=NO_REQUEST_ID
)


def normalize_request_id(value: str | bytes | None) -> str:
    """The client's request ID if it is safe to log, else a new random UUID."""
    if isinstance(value, bytes):
        value = value.decode("ascii", errors="replace")
    value = (value or "").strip()
    if _VALID_REQUEST_ID.match(value):
        return value
    return str(uuid.uuid4())


def request_id_from_metadata(metadata: Iterable[tuple[str, str | bytes]] | None) -> str:
    for key, value in metadata or ():
        if key.lower() == REQUEST_ID_METADATA_KEY:
            return normalize_request_id(value)
    return normalize_request_id(None)


def join_request_ids(request_ids: Iterable[str]) -> str:
    """Label for a log line that covers several requests (a worker microbatch)."""
    unique = list(dict.fromkeys(request_ids))
    if not unique:
        return NO_REQUEST_ID
    shown = ",".join(unique[:MAX_JOINED_REQUEST_IDS])
    hidden = len(unique) - MAX_JOINED_REQUEST_IDS
    return f"{shown},+{hidden} more" if hidden > 0 else shown


class RequestIdFilter(logging.Filter):
    """Sets ``record.request_id`` to the current request ID."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def log_handler(stream=None) -> logging.Handler:
    """A stderr handler that writes ``LOG_FORMAT`` with UTC timestamps."""
    formatter = logging.Formatter(LOG_FORMAT, LOG_DATE_FORMAT)
    formatter.converter = time.gmtime
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(formatter)
    handler.addFilter(RequestIdFilter())
    return handler


def configure_logging(level: int | str = logging.INFO) -> None:
    """Log to stderr in ``LOG_FORMAT``; used by the server and its model workers."""
    logging.basicConfig(handlers=[log_handler()], level=level, force=True)
    # huggingface_hub writes its records with a stderr handler of its own and
    # still passes them on, so they would also reach this handler and appear
    # twice. They stay in its own format, as before.
    logging.getLogger("huggingface_hub").propagate = False
