#!/usr/bin/env python3
"""Attach venue-level SJR metrics to S2-annotated papers.

Reads S2-annotated records (one paper per line) and the tidied SCImago
journal table (one journal per line, from `tidy-scimago-journals.py`),
and joins each paper's venue to the journal it came from.

Matching is by normalized title (lowercase, letters/digits/spaces) between
S2's `venue` field and SCImago's `title`. S2 sometimes abbreviates a venue
("Phys. Rev. Lett.") that SCImago spells out ("Physical Review Letters");
those miss and are counted so the join's coverage is visible, not silent.

Per matched paper, these keys are added (and set to null when the paper
has no venue or the venue isn't in the table):
  journal                the SCImago title
  journal_sjr            S-journal rank (a venue-level constant)
  journal_sjr_quartile   best quartile 1-4 (1 = top 25%)
  journal_category       that journal's main subject category

Usage:
    python attach-journal-metrics.py SRC.jsonl DST.jsonl --journals J.jsonl
"""
import argparse
import json
import sys
from pathlib import Path


def _norm(title):
    """Lowercase, letters/digits/spaces only: the venue-match key."""
    return "".join(ch for ch in (title or "").lower() if ch.isalnum() or ch.isspace()).strip()


# editorial suffixes S2 tacks onto a venue that SCImago does not list
# ("Phys. Rev. Lett. (Printed ed.)"); dropped before matching.
_EDITION_SUFFIXES = (
    "printed ed",
    "online ed",
    "print edition",
    "online edition",
    "print version",
)


def _variants(venue):
    """Yield the venue's match keys, most-specific first: as-is, then with
    a trailing parenthetical and a trailing editorial suffix stripped."""
    keys = [_norm(venue)]
    base = venue
    if "(" in base:  # "(Printed ed.)" etc. trailing parenthetical
        base = base[: base.rindex("(")].strip()
    for suffix in _EDITION_SUFFIXES:  # also handle the suffix un-parenthesized
        if base.lower().endswith(suffix):
            base = base[: -len(suffix)].strip()
    if base and _norm(base) not in keys:
        keys.append(_norm(base))
    return [k for k in keys if k]


NULLS = ("journal", "journal_sjr", "journal_sjr_quartile", "journal_category")


def attach(record, by_title):
    venue = ((record.get("s2") or {}).get("venue") or "").strip()
    journal = next((by_title[k] for k in _variants(venue) if k in by_title), None)
    if journal:
        record["journal"] = journal["title"]
        record["journal_sjr"] = journal["sjr"]
        record["journal_sjr_quartile"] = journal["sjr_quartile"]
        # the best (lowest-numbered) quartile category is listed first in
        # SCImago's main sheet; that is the venue's headline category
        record["journal_category"] = journal["categories"][0] if journal["categories"] else None
    else:
        for key in NULLS:
            record[key] = None
    return venue, bool(journal)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--journals", required=True)
    args = p.parse_args()

    by_title = {}
    with open(args.journals, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                j = json.loads(line)
                by_title[_norm(j["title"])] = j
    print(f"{len(by_title)} journals loaded", file=sys.stderr)

    matched = 0
    no_venue = 0
    missed = set()
    n = 0
    rows = []
    with open(args.src, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            n += 1
            venue, ok = attach(rec, by_title)
            if ok:
                matched += 1
            elif venue:
                missed.add(venue)
            else:
                no_venue += 1
            rows.append(rec)

    Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    with open(args.dst, "w", encoding="utf-8") as out:
        for rec in rows:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"{n} records: {matched} matched, {no_venue} without a venue, "
        f"{len(missed)} venue(s) not in the SCImago table -> {args.dst}",
        file=sys.stderr,
    )
    if missed:
        print(f"  unmatched venues, e.g.: "
              f"{', '.join(sorted(missed)[:8])}", file=sys.stderr)


if __name__ == "__main__":
    main()
