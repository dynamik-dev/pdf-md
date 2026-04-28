from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

Event = dict[str, Any]
EventCallback = Callable[[Event], None]


@dataclass
class Emitter:
    """Writes structured events to a JSONL file and forwards them to an
    optional callback (e.g. a TUI renderer). Thread/async-safe: calls from
    worker threads are serialized by an internal lock."""

    events_path: Path
    on_event: EventCallback | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _fh: Any = field(default=None, repr=False)

    def open(self) -> None:
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.events_path.open("a", encoding="utf-8")

    def close(self) -> None:
        if self._fh is not None:
            self._fh.flush()
            self._fh.close()
            self._fh = None

    def emit(self, type_: str, **payload: Any) -> None:
        event: Event = {"ts": time.time(), "type": type_, **payload}
        line = json.dumps(event, default=str)
        with self._lock:
            if self._fh is not None:
                self._fh.write(line + "\n")
                self._fh.flush()
        if self.on_event is not None:
            try:
                self.on_event(event)
            except Exception:  # noqa: BLE001 — renderer must never crash the run
                logging.getLogger(__name__).exception("on_event callback failed")


def attach_file_logger(log_path: Path, level: int = logging.INFO) -> logging.Handler:
    """Route the `pdf2md` logger tree to a run-scoped log file.
    Returns the handler so the caller can detach it after the run."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    handler.setLevel(level)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"),
    )
    logging.getLogger("pdf2md").addHandler(handler)
    logging.getLogger("pdf2md").setLevel(level)
    return handler


def detach_file_logger(handler: logging.Handler) -> None:
    logging.getLogger("pdf2md").removeHandler(handler)
    handler.close()
