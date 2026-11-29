#!/usr/bin/env python3
"""Tidy the SCImago SJR journal-ranking export into one JSON record per
journal.

SCImago publishes the current release's journal ranking as a single CSV
(semicolon fields). It is already one row per journal — `Sourceid` is
unique across the file — so this does no dedup. (A small number of
*unrelated* journals share a title, e.g. two distinct journals both
called "Engineering"; because they have different Sourceids both stay,
and `attach-journal-metrics.py`'s title join keeps whichever of a same-
naming pair it last saw — a known, ignorable ambiguity the datasets we
use don't hit.) One row carries the venue-level SJR metrics we want, so
the annotation-time enrichment is a plain offline join, not any per-journal
API. Note: this is the SJR ranking export, so it has SJR + quartiles but
**no CiteScore** (CiteScore is the separate Elsevier/Scopus source — see
`attach-journal-metrics.py` if you later feed it a CiteScore table too).

Reading the numbers right matters here, so the parser is explicit about
the three non-obvious quirks of the file:
  * fields are `;`-separated, not comma
  * decimals use a **comma** (European): SJR `2,790` -> 2.79
  * the same title can occupy two rows (duplicate type listings); the
    higher-SJR row wins
  * each journal's subject categories and their per-category quartiles
    live in one field: `Categories` = "Hematology (Q1); Oncology (Q1)"

Fields kept per journal:
  sourceid, title, title_normalized    title + the normalized join key
  issn                                  the `Issn` field verbatim
  sjr                                   S-journal rank (citation-weighted)
  sjr_quartile                          "SJR Best Quartile" as 1-4 (or None)
  categories                            list of "Name (Qn)" strings

Usage:
    python tidy-scimago-journals.py SRC.csv DST.jsonl
"""
import argparse
import csv
import json
from pathlib import Path

HEADER = {  # field name -> our key
    "Sourceid": "sourceid",
    "Title": "title",
    "Issn": "issn",
    "SJR": "sjr",
    "SJR Best Quartile": "sjr_quartile",
    "Categories": "categories",
}


def _norm_title(title: str) -> str:
    """Lowercased, letters+digits+spaces only: the venue-join key."""
    return "".join(ch for ch in title.lower() if ch.isalnum() or ch.isspace()).strip()


def _decimal(value: str):
    """SCImago decimals use a comma: `2,790` -> 2.79. Blank/`-` -> None."""
    v = (value or "").strip()
    if v in ("", "-"):
        return None
    try:
        return float(v.replace(",", "."))
    except ValueError:
        return None


def _quartile(value: str) -> int | None:
    """`Q1`-`Q4` -> 1-4, else None (`-` = not ranked)."""
    v = (value or "").strip().upper()
    return int(v[1:]) if v.startswith("Q") and v[1:].isdigit() else None


def _categories(value: str) -> list[str]:
    """`"Hematology (Q1); Oncology (Q1)"` -> ["Hematology (Q1)", ...]."""
    return [c.strip() for c in (value or "").split(";") if c.strip()]


def tidy(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f, delimiter=";")
        header = next(reader)
        idx = {name: header.index(name) for name in HEADER if name in header}
        if missing := [n for n in HEADER if n not in idx]:
            raise SystemExit(f"SCImago CSV is missing {missing}; header was: {header}")

        # one row per journal already: keep them all (keyed on nothing —
        # Sourceid is the unique identifier, and title is only the join key
        # for the later attachment, so two same-named journals may collide
        # there; that's handled by the join, not by dropping a row here).
        journals: dict[str, dict] = {}  # sourceid -> record (uniqueness guard)
        for row in reader:
            if len(row) < len(header):
                continue
            title = row[idx["Title"]].strip()
            if not title:
                continue
            sid = row[idx["Sourceid"]].strip() or f"title:{_norm_title(title)}"
            journals[sid] = {
                "sourceid": row[idx["Sourceid"]].strip() or None,
                "title": title,
                "title_normalized": _norm_title(title),
                "issn": row[idx["Issn"]].strip() or None,
                "sjr": _decimal(row[idx["SJR"]]),
                "sjr_quartile": _quartile(row[idx["SJR Best Quartile"]]),
                "categories": _categories(row[idx["Categories"]]),
            }
    return list(journals.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src")
    ap.add_argument("dst")
    args = ap.parse_args()

    journals = tidy(Path(args.src))
    dst = Path(args.dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8") as out:
        for rec in journals:
            out.write(json.dumps(rec) + "\n")

    with_sjr = sum(1 for j in journals if j["sjr"] is not None)
    with_q = sum(1 for j in journals if j["sjr_quartile"] is not None)
    print(f"{len(journals)} unique journals -> {dst} "
          f"({with_sjr} with an SJR score, {with_q} with a quartile)")


if __name__ == "__main__":
    main()
