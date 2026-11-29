#!/usr/bin/env python3
"""Pick N arXiv papers that have multiple versions.

Reads the DOI-filtered arXiv snapshot, keeps papers with at least
--min-versions (default 3 — a v1/v2-only chain gives a single
comparison point, so the version axis needs 3+), whose first version
was posted from --year-floor to today, and not within the last
--ceiling-days (recent papers haven't had time to collect citations).
Picks N of the rest at random (reservoir sampling) and writes one line
per picked paper, all of its versions included. If fewer than N papers
are eligible it takes all of them (with a warning), so a narrow window
never aborts the pipeline.

Usage:
  python sample-version-chains.py SRC.jsonl DST.jsonl N
      [--seed S] [--year-floor Y] [--ceiling-days D] [--min-versions V]

The same N and --seed pick the same papers.
"""
import argparse
import json
import random
import sys
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path


def parse_arxiv_rfc(s):
    """arXiv's version timestamps are RFC-2822 with a ' GMT' suffix.
    parsedate_to_datetime handles the rest once we trim that part; the
    result is offset-naive, so stamp UTC on the way out."""
    s = (s or "").replace(" GMT", "").strip()
    try:
        dt = parsedate_to_datetime(s)
    except (ValueError, TypeError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def eligible(rec, floor, ceiling, min_versions):
    vs = rec.get("versions") or []
    if len(vs) < min_versions:
        return False
    dt = parse_arxiv_rfc(vs[0].get("created"))
    if dt is None:
        return False
    return floor <= dt <= ceiling


def reservoir_sample(records, n, rng):
    """Pick n random records from a list we can only pass through once,
    streaming through it in a single pass. Output keeps the input order."""
    if n <= 0:
        return []
    if len(records) <= n:
        return list(records)
    sample = records[:n]
    for i, rec in enumerate(records[n:]):
        j = rng.randint(0, i + n)  # 0..i+n inclusive
        if j < n:
            sample[j] = rec
    return sample


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("n", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-versions", type=int, default=3,
                   help="keep only papers with at least this many "
                        "versions (default 3: a v1/v2-only chain is a "
                        "single comparison point, not a version axis)")
    p.add_argument("--year-floor", type=int, default=2015)
    p.add_argument("--ceiling-days", type=int, default=365,
                   help="skip papers first posted within this many days "
                        "of today (citations haven't had time to accrue)")
    args = p.parse_args()

    today = datetime.now(timezone.utc)
    floor = datetime(args.year_floor, 1, 1, tzinfo=timezone.utc)
    ceiling = today - timedelta(days=args.ceiling_days)
    print(f"window: {floor.date()} .. {ceiling.date()}  "
          f"(today={today.date()})", file=sys.stderr)

    rng = random.Random(args.seed)
    eligible_records = []
    with open(args.src, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if eligible(rec, floor, ceiling, args.min_versions):
                eligible_records.append(rec)

    if args.n > len(eligible_records):
        print(f"warning: requested {args.n} but only "
              f"{len(eligible_records)} eligible; sampling all",
              file=sys.stderr)
    chosen = reservoir_sample(eligible_records, args.n, rng)
    Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    with open(args.dst, "w", encoding="utf-8") as out:
        for rec in chosen:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {len(chosen)} chains -> {args.dst} "
          f"(from {len(eligible_records)} eligible, seed={args.seed})",
          file=sys.stderr)


if __name__ == "__main__":
    main()
