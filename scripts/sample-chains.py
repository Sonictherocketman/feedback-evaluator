#!/usr/bin/env python3
"""Pick N arXiv papers that have multiple versions (a "version chain").

Streams the arXiv snapshot (one record per line, possibly many GB) in a
single pass and reservoir-samples the eligible papers, so the whole input
never needs to be in memory. A paper is eligible when every one of these
holds:

  * it has at least --min-versions (default 3: a v1/v2 chain is one
    comparison point, not a trend the version axis needs)
  * its first version was posted on/after --year-floor (default 2015)
    and not within the latest --ceiling-days of today (recent papers
    haven't had time to collect citations yet; use a fixed --ceiling-date
    instead for a fully reproducible run)

The pick is on the *version* property only, not on DOI presence: S2
enrichment (the annotate stage) looks up by DOI and falls back to the
arXiv id, so papers that never had a DOI still get annotated.

Writes one line per picked paper, all of its versions included. The same
--seed and window pick the same papers. If fewer than N papers are
eligible it takes all of them (with a warning), so a narrow window never
aborts the pipeline.

Usage:
  python3 sample-chains.py SRC.jsonl DST.jsonl N
      [--seed S] [--year-floor Y] [--ceiling-date YYYY-MM-DD]
      [--ceiling-days D] [--min-versions V]
"""
import argparse
import json
import random
import sys
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path


def parse_arxiv_rfc(s):
    """arXiv's version timestamps are RFC-2822 with a ' GMT' suffix
    ("Sun, 31 Jul 2022 19:35:43 GMT"). parsedate_to_datetime can't parse
    the bare ' GMT' token, so trim it; the result is offset-naive, so
    stamp UTC on the way out."""
    s = (s or "").replace(" GMT", "").strip()
    try:
        dt = parsedate_to_datetime(s)
    except (ValueError, TypeError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def first_version_dt(rec):
    versions = rec.get("versions") or []
    return parse_arxiv_rfc(versions[0].get("created")) if versions else None


def eligible(rec, *, min_versions, floor, ceiling):
    versions = rec.get("versions") or []
    if len(versions) < min_versions:
        return False
    dt = first_version_dt(rec)
    return dt is not None and floor <= dt <= ceiling


def stream_reservoir(lines, *, n, rng, eligible_fn):
    """Reservoir-sample *n* records from a one-pass stream of *lines*
    (filtering through *eligible_fn*). O(1) memory: never holds the
    stream, only the current reservoir."""
    reservoir = []
    eligible_count = 0
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not eligible_fn(rec):
            continue
        eligible_count += 1
        if len(reservoir) < n:
            reservoir.append(rec)
        else:
            j = rng.randrange(eligible_count)  # 0..eligible_count-1
            if j < n:
                reservoir[j] = rec
    return reservoir, eligible_count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("n", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-versions", type=int, default=3,
                   help="keep only papers with at least this many versions")
    p.add_argument("--year-floor", type=int, default=2015,
                   help="first version must be posted in this year or later")
    p.add_argument("--ceiling-date", default=None,
                   help="reproducible run: YYYY-MM-DD, skip papers first "
                        "posted on/after this date")
    p.add_argument("--ceiling-days", type=int, default=365,
                   help="skip papers first posted within this many days of "
                        "today (ignored if --ceiling-date is set)")
    args = p.parse_args()
    if args.n <= 0:
        sys.exit("N must be positive")

    today = datetime.now(timezone.utc)
    if args.ceiling_date:
        ceiling = datetime.fromisoformat(args.ceiling_date).replace(
            tzinfo=timezone.utc)
        window_note = f"fixed ceiling {args.ceiling_date}"
    else:
        ceiling = today - timedelta(days=args.ceiling_days)
        window_note = f"today-{args.ceiling_days}d = {ceiling.date()}"
    floor = datetime(args.year_floor, 1, 1, tzinfo=timezone.utc)
    print(f"window: {floor.date()} .. {ceiling.date()} ({window_note})",
          file=sys.stderr)

    def ok(rec):
        return eligible(rec, min_versions=args.min_versions,
                        floor=floor, ceiling=ceiling)

    rng = random.Random(args.seed)
    with open(args.src, encoding="utf-8") as f:
        reservoir, eligible_count = stream_reservoir(
            f, n=args.n, rng=rng, eligible_fn=ok)

    if args.n > eligible_count:
        print(f"warning: requested {args.n} but only {eligible_count} "
              "eligible; taking all", file=sys.stderr)

    # reservoir keeps input order; sort by id so output is stable & tidy
    reservoir.sort(key=lambda r: r.get("id", ""))
    Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    with open(args.dst, "w", encoding="utf-8") as out:
        for rec in reservoir:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {len(reservoir)} chains -> {args.dst} "
          f"(from {eligible_count} eligible, seed={args.seed})",
          file=sys.stderr)


if __name__ == "__main__":
    main()
