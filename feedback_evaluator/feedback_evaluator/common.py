"""Shared primitives: JSONL I/O, atomic writes, time, small coercions.

Every stage of the pipeline persists its results line-by-line so a long
run can be killed and resumed: a record is durable before the next one
starts, and the final in-memory set is rewritten from the dict at the
end of each stage (so the on-disk file never carries stale duplicates).
Functions here are the only place that touches the file format.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path


def utc_now_iso() -> str:
    """Current time as an ISO-8601 UTC string (seconds precision)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def is_number(value) -> bool:
    """True for int/float but not bool (the usual Python gotcha:
    ``bool`` is a subclass of ``int`` and would otherwise count)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def coerce_int(value) -> int | None:
    """Best-effort ``int``; None for a missing/empty/bool/non-numeric value."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def coerce_float(value) -> float | None:
    """Best-effort ``float``; None for a missing/empty/bool/non-numeric value."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def quiet_pypdf() -> None:
    """Silence pypdf's chatty font warnings (harmless for TeX PDFs).

    Call from each module that imports ``pypdf`` so the logger is set once
    no matter which extraction entry point runs first.
    """
    logging.getLogger("pypdf").setLevel(logging.ERROR)


def iter_jsonl(path: os.PathLike | str):
    """Yield parsed JSON objects from a JSONL file; silent if missing
    (a stage may read a file that simply hasn't been produced yet)."""
    path = Path(path)
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_jsonl(path: os.PathLike | str) -> list[dict]:
    """All rows of a JSONL file, in file order (empty if missing)."""
    return list(iter_jsonl(path))


def dump_jsonl(rows) -> str:
    """Serialise *rows* to JSONL text (one compact object per line)."""
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def dump_json(obj, indent: int = 2) -> str:
    """Serialise *obj* to pretty JSON with a trailing newline."""
    return json.dumps(obj, indent=indent, ensure_ascii=False) + "\n"


def write_text_atomic(path: os.PathLike | str, text: str) -> None:
    """Write *text* as UTF-8, atomically (tmp file + ``os.replace``) so
    a reader never sees a half-written file. Creates parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


def append_jsonl(path: os.PathLike | str, row: dict) -> None:
    """Append one JSON object as a single line to *path* (creating it).
    Flushed immediately so a killed run resumes cleanly."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
