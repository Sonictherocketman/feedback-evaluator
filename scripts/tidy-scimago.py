#!/usr/bin/env python3
"""Tidy the SCImago SJR journal-ranking CSV into one JSON record per journal.

SCImago publishes its ranking as a single CSV (one row per journal;
`Sourceid` is unique). This keeps only the venue-level metrics the study
needs and writes them out as JSONL that the annotate stage joins onto.

The file has three non-obvious quirks the parser handles explicitly:
  * fields are `;`-separated, not comma-separated
  * decimals use a **comma** (European form): SJR `2,790` -> 2.79
  * the same title can appear on two rows (duplicate type listings); the
    higher-SJR row wins so the venue join is deterministic
  * each journal's subject categories and their per-category quartiles live
    in one field: `Categories` = "Hematology (Q1); Oncology (Q1)"

Note: this is the SJR ranking export, so it has SJR + quartiles but **no
CiteScore** (that's the separate Elsevier/Scopus source).

Fields kept per journal:
  sourceid, title, title_normalized  (title + the venue-join key)
  issn, sjr, sjr_quartile (1-4, None when unranked),
  categories (list of "Name (Qn)" strings)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HEADER = {  # SCImago column -> our key
    "Sourceid": "sourceid",
    "Title": "title",
    "Issn": "issn",
    "SJR": "sjr",
    "SJR Best Quartile": "sjr_quartile",
    "Categories": "categories",
}


def norm_title(title: str) -> str:
    """Lowercased, letters+digits+spaces only: the venue-join key."""
    return "".join(ch for ch in (title or "").lower()
                   if ch.isalnum() or ch.isspace()).strip()


def decimal(value: str):
    """SCImago decimals use a comma: `2,790` -> 2.79. '' / '-' -> None."""
    v = (value or "").strip()
    if v in ("", "-"):
        return None
    try:
        return float(v.replace(",", "."))
    except ValueError:
        return None


def quartile(value: str):
    """`Q1`-`Q4` -> 1-4, else None (`-` = not ranked)."""
    v = (value or "").strip().upper()
    return int(v[1:]) if v.startswith("Q") and v[1:].isdigit() else None


def categories(value: str):
    """`"Hematology (Q1); Oncology (Q1)"` -> ["Hematology (Q1)", ...]."""
    return [c.strip() for c in (value or "").split(";") if c.strip()]


def tidy(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f, delimiter=";")
        header = next(reader)
        idx = {name: header.index(name) for name in HEADER
               if name in header}
        missing = [n for n in HEADER if n not in idx]
        if missing:
            sys.exit(f"SCImago CSV is missing {missing}; got: {header}")

        journals = {}  # sourceid -> record (Sourceid is unique)
        for row in reader:
            if len(row) < len(header):
                continue
            title = row[idx["Title"]].strip()
            if not title:
                continue
            sid = row[idx["Sourceid"]].strip() or f"title:{norm_title(title)}"
            rec = {
                "sourceid": row[idx["Sourceid"]].strip() or None,
                "title": title,
                "title_normalized": norm_title(title),
                "issn": row[idx["Issn"]].strip() or None,
                "sjr": decimal(row[idx["SJR"]]),
                "sjr_quartile": quartile(row[idx["SJR Best Quartile"]]),
                "categories": categories(row[idx["Categories"]]),
            }
            # a title can appear twice (type listings); the higher-SJR
            # row wins so the join is deterministic across duplicates
            prev = journals.get(sid)
            if prev is None or (rec["sjr"] or -1) > (prev["sjr"] or -1):
                journals[sid] = rec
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

    with_sjr = sum(1 for j in journals if j["sjr"] is not None)
    with_q = sum(1 for j in journals if j["sjr_quartile"] is not None)
    print(f"{len(journals)} journals -> {dst} "
          f"({with_sjr} with an SJR, {with_q} with a quartile)",
          file=sys.stderr)


if __name__ == "__main__":
    main()
