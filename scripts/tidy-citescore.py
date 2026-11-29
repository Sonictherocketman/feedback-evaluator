#!/usr/bin/env python3
"""Tidy the Elsevier CiteScore source export (xlsx) into one JSON record
per journal.

The export is one sheet, one row per journal (``Source title`` unique),
from the CiteScore "source results" download. Two things need explicit
handling:

  * the ``Highest percentile`` column packs three values in one cell:
    ``"99.0%\\n1/428\\nOncology"`` — the top percentile (higher = better),
    the rank ``1`` of ``428`` within its CiteScore subject, and that
    subject. This is the CiteScore-specific signal the study carries
    alongside SJR (SCImago ranks differently and has no CiteScore); only
    some cells have all three lines (a top-of-field journal's subject line
    can be absent), so the parser nulls whatever part is missing.
  * the numeric metrics (CiteScore, SNIP, SJR, ...) are already float in
    the workbook but a handful come through empty (``N/A`` / ``-`` / a
    blank cell) -> those become None.

The join key is the venue's normalized title (lowercase, alnum+space),
matching ``journal.normalize_venue`` — the same key the annotate stage
uses for the SCImago join, so both tables key identically.

Fields kept per journal:
  title, title_normalized, publisher,
  citescore, percentile, rank, rank_total, subject,
  citations_window, documents_window, percent_cited, snip, sjr

Usage:
  python3 tidy-citescore.py SRC_export.xlsx DST_citescore.jsonl

Needs openpyxl (``pip install -e "feedback_evaluator[dev]"`` provides it).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import openpyxl

# xlsx column -> our key
HEADER = {
    "Source title": "title",
    "CiteScore": "citescore",
    "Highest percentile": "highest_percentile",
    "2022-25 Citations": "citations_window",
    "2022-25 Documents": "documents_window",
    "% Cited": "percent_cited",
    "SNIP": "snip",
    "SJR": "sjr",
    "Publisher": "publisher",
}

_PERCENTILE_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*%")


def norm_title(title: str) -> str:
    """Lowercased, letters+digits+spaces only: the venue-join key (mirrors
    ``journal.normalize_venue`` so both tables key on the same string)."""
    return "".join(ch for ch in (title or "").lower()
                   if ch.isalnum() or ch.isspace()).strip()


def percent(v):
    """A metric cell -> float. The workbook stores most as float, but a
    missing value comes through as ``None`` or a sentinel string (``N/A``,
    ``-``) -> any of those (or anything non-numeric) -> None."""
    if v is None:
        return None
    if isinstance(v, str):
        v = v.strip()
        if v in ("", "-", "N/A", "n/a"):
            return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def to_int(v):
    """A count cell (the workbook stores these as float) -> int, or None."""
    f = percent(v)
    return int(f) if f is not None else None


def split_percentile(cell):
    """``"99.0%\\n1/428\\nOncology"`` -> (percentile, rank, rank_total,
    subject). Any part that's missing/malformed becomes None (the subject,
    being free text, is kept as-is or None)."""
    percentile = rank = rank_total = None
    subject = None
    if cell is None:
        return None, None, None, None
    lines = [ln.strip() for ln in str(cell).replace("\r", "\n").split("\n")
             if ln.strip()]
    head = lines[0] if lines else ""
    m = _PERCENTILE_RE.match(head)
    if m:
        try:
            percentile = float(m.group(1))
        except ValueError:
            pass
    for part in lines:
        if "/" in part:
            a, _, b = part.partition("/")
            if a.isdigit() and b.isdigit():
                rank, rank_total = int(a), int(b)
            break
    if len(lines) >= 3:
        subject = lines[2] or None
    return percentile, rank, rank_total, subject


def tidy(path) -> list[dict]:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    it = ws.iter_rows(values_only=True)
    header = [("" if c is None else str(c)) for c in next(it)]
    # target-key -> column position (keyed by our name so tidy() reads
    # raw[idx["citescore"]])
    idx = {
        target: header.index(source)
        for source, target in HEADER.items()
        if source in header
    }
    missing = [source for source in HEADER if source not in header]
    if missing:
        sys.exit(f"CiteScore export is missing {missing}; got: {header}")

    journals = {}  # normalized title -> record
    for raw in it:
        if raw is None:
            continue
        title = raw[idx["title"]]
        if title is None or not str(title).strip():
            continue
        title = str(title).strip()
        pct, rank, rank_total, subject = split_percentile(
            raw[idx["highest_percentile"]]
        )
        rec = {
            "title": title,
            "title_normalized": norm_title(title),
            "publisher": (
                raw[idx["publisher"]].strip()
                if raw[idx["publisher"]] is not None
                else None
            ) or None,
            "citescore": percent(raw[idx["citescore"]]),
            "percentile": pct,
            "rank": rank,
            "rank_total": rank_total,
            "subject": subject,
            "citations_window": to_int(raw[idx["citations_window"]]),
            "documents_window": to_int(raw[idx["documents_window"]]),
            "percent_cited": percent(raw[idx["percent_cited"]]),
            "snip": percent(raw[idx["snip"]]),
            "sjr": percent(raw[idx["sjr"]]),
        }
        # a title could appear twice (re-run overlap); the higher-CiteScore
        # row wins so the join is deterministic
        key = rec["title_normalized"]
        prev = journals.get(key)
        if prev is None or (rec["citescore"] or 0) > (prev["citescore"] or 0):
            journals[key] = rec
    return list(journals.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src")
    p.add_argument("dst")
    args = p.parse_args()

    journals = tidy(Path(args.src))
    dst = Path(args.dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8") as out:
        for rec in journals:
            out.write(json.dumps(rec) + "\n")

    with_score = sum(1 for j in journals if j["citescore"] is not None)
    with_subj = sum(1 for j in journals if j["subject"] is not None)
    print(f"{len(journals)} journals -> {dst} "
          f"({with_score} with a CiteScore, {with_subj} with a subject)",
          file=sys.stderr)


if __name__ == "__main__":
    main()
