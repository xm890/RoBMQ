"""Structured logger factory controlled by ``ROBMQ_LOG_LEVEL`` (default: INFO)."""
from __future__ import annotations

import logging
import os
import sys

_FORMAT = "[%(asctime)s][%(levelname)s][%(name)s] %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"
_CONFIGURED = False


def _configure_root() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    level_name = os.environ.get("ROBMQ_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
    root = logging.getLogger("robmq")
    root.setLevel(level)
    root.handlers.clear()
    root.addHandler(handler)
    root.propagate = False
    _CONFIGURED = True


def init_logger(name: str) -> logging.Logger:
    """Return a child logger under the unified ``robmq`` namespace."""
    _configure_root()
    short = name if name.startswith("robmq.") or name == "robmq" else f"robmq.{name}"
    return logging.getLogger(short)
