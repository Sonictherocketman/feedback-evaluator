#!/usr/bin/env python3
"""Tidy the SCImago (SCImago Journal & Country Rank) journal export into
one JSON record per journal, and (best-effort) fetch that export.

SCImago publishes the journal list of the current release as a single CSV
(one row per journal, its main subject category; the per-category ranking
is a separate, larger export this does not use). One row already carries
the venue-level metrics we want, so the enrichment at annotation time is
a plain offline join, not any per-journal API.

SCImago sits behind a Cloudflare JS challenge, so a plain HTTP client gets
a "Just a moment..." page instead of the CSV. The primary path is therefore
a CSV you save from a browser:

    # primary — tidy a CSV you downloaded in a browser:
    python fetch-scimago-journals.py DST.jsonl --csv downloaded.csv

    # best-effort — try the HTTP export directly; works only where the
    # client clears Cloudflare, otherwise prints what to fetch by hand:
    python fetch-scimago-journals.py DST.jsonl --fetch

A DST.jsonl already produced from a source CSV is re-tidied from that CSV
without refetching; `--fetch`/`--force` refetches first. SCImago's robots
policy permits the one-off batch export this performs.

Fields kept per journal:
  title / title_normalized   main sheet name + a normalized join key
  issn_print, issn_electronic
  category                   main subject category (e.g. "Physics, nuclear")
  sjr                        S-journal rank (citation-weighted, 0-7.25)
  sjr_quartile               SCImago Q1-Q4 (1-4)
  sjr_percentile             SCImago percentile (0-100)
  citescore                  CiteScore, normalized 3-year citation count
  citescore_quartile         CiteScore Q1-Q4 (1-4)
"""
import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

CSV_URL = (
    "https://www.scimagojr.com/journals.php?year=&q=1%3A%22%22&p=1%3A"
    "1%3A%22%22&csv=1"
)
# the fields this script reads, each located in the export's header row by a
# list of accepted column names (SCImago has renamed columns between
# releases; if a field's aliases all miss, tidy_csv exits and prints the real
# headers, so a layout change is a one-line alias fix, not silent nulls).
FIELD_ALIASES = {
    "title": ["Title"],
    "issn_print": ["ISSN (print)", "ISSN print"],
    "issn_electronic": ["ISSN (electronic)", "ISSN electronic"],
    "category": ["Category"],
    "sjr": ["SJR score", "SJR"],
    "sjr_quartile": ["SJR Quartile", "Quartile"],
    "sjr_percentile": ["SJR Percentile", "Percentile"],
    "citescore": ["CiteScore", "CiteScore (Year)", "Cite Score"],
    "citescore_quartile": ["CiteScore Quartile", "CiteScore (Quartile)"],
}
MIN_BYTES = 100_000  # the journal export is several MB; less means a block page
CLOUDFLARE_MARKERS = re.compile(
    r"just a moment|challenge-platform|cf-browser-verification|attention required",
    re.I,
)


def _norm_title(title: str) -> str:
    """Lowercased, punctuation-stripped journal title: the join key."""
    return "".join(ch for ch in title.lower() if ch.isalnum() or ch.isspace()).strip()


def _num(value):
    """Float or None ('' and '?' are SCImago's 'not available')."""
    if value in (None, "", "?"):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _quartile(value):
    """'Q1'-'Q4' -> 1-4, else None."""
    v = (value or "").strip().upper()
    if v.startswith("Q") and v[1:].isdigit():
        return int(v[1:])
    return None


def is_cloudflare_block(text: str) -> bool:
    """True when text is a Cloudflare challenge page, not the CSV."""
    head = text[:4000].lstrip()[:2000]
    return head.startswith("<!DOCTYPE html") or bool(CLOUDFLARE_MARKERS.search(text))


def tidy_csv(text: str) -> list[dict]:
    """Parsed CSV text -> one record per journal (main-category row).

    Locates each FIELD_ALIASES column in the header row; exits with the
    header printed if a field's aliases all miss (a SCImago layout change
    that must surface instead of silently writing nulls).
    """
    if is_cloudflare_block(text):
        raise SystemExit(
            "input is a Cloudflare challenge page, not the SCImago CSV. "
            "Download the journal export in a browser and pass it via --csv "
            f"(the export URL to try: {CSV_URL})"
        )
    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration:
        raise SystemExit("SCImago CSV is empty")
    cols = {}
    for field, aliases in FIELD_ALIASES.items():
        for alias in aliases:
            if alias in header:
                cols[field] = header.index(alias)
                break
    if missing := [f for f in FIELD_ALIASES if f not in cols]:
        raise SystemExit(
            f"SCImago CSV lacks columns for {missing}; header was: {header}"
        )
    # echo the resolved mapping once, so the first run makes the column ->
    # field correspondence visible
    print(
        "columns: "
        + ", ".join(
            f"{f}<-{header[i]}" for f, i in sorted(cols.items(), key=lambda kv: kv[1])
        ),
        file=sys.stderr,
    )
    journals = []
    for row in reader:
        if not row or len(row) < len(header):
            continue
        title = row[cols["title"]].strip()
        if not title:
            continue
        journals.append(
            {
                "title": title,
                "title_normalized": _norm_title(title),
                "issn_print": row[cols["issn_print"]].strip() or None,
                "issn_electronic": row[cols["issn_electronic"]].strip() or None,
                "category": row[cols["category"]].strip() or None,
                "sjr": _num(row[cols["sjr"]]),
                "sjr_quartile": _quartile(row[cols["sjr_quartile"]]),
                "sjr_percentile": _num(row[cols["sjr_percentile"]]),
                "citescore": _num(row[cols["citescore"]]),
                "citescore_quartile": _quartile(row[cols["citescore_quartile"]]),
            }
        )
    return journals


def _fetch() -> str:
    """Best-effort HTTP export; raises SystemExit with guidance if the
    client is blocked (Cloudflare) or the response is not the CSV."""
    print(f"downloading {CSV_URL}", file=sys.stderr)
    try:
        data = urlopen(CSV_URL, timeout=120).read()
    except (HTTPError, URLError) as exc:
        body = ""
        if isinstance(exc, HTTPError):
            body = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(
            f"the automated fetch failed ({exc}). If this is SCImago's "
            "Cloudflare challenge, download the journal export in a browser "
            f"and re-run with:  --csv <your-download.csv>\n  export URL: {CSV_URL}"
            + (f"\n  (response was {len(body)} bytes of: {body[:120]!r})"
               if body else "")
        ) from None
    text = data.decode("utf-8", errors="replace")
    if is_cloudflare_block(text):
        raise SystemExit(
            "SCImago's Cloudflare challenge blocked the automated fetch "
            f"({len(data)} bytes of challenge HTML, not the CSV). "
            "Download the journal export in a browser and re-run with "
            f"  --csv <your-download.csv> \n  the export to fetch: {CSV_URL}"
        )
    if len(data) < MIN_BYTES:
        raise SystemExit(
            f"response too small for the journal export ({len(data)} bytes);"
            " likely a block or redirect page. Fetch by hand and pass --csv."
        )
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dst")
    ap.add_argument("--csv", help="a SCImago journal CSV to tidy (primary path)")
    ap.add_argument("--fetch", action="store_true",
                    help=f"attempt the HTTP export ({CSV_URL})")
    ap.add_argument("--force", action="store_true",
                    help="refetch instead of re-tidying a cached export")
    args = ap.parse_args()
    dst = Path(args.dst)
    # the exported CSV we tidy (whether user-provided or fetched/cached);
    # it lives next to the JSONL so re-runs re-tidy without a second fetch
    src_csv = Path(args.csv) if args.csv else Path(args.dst + ".csv")

    text = None
    if args.csv and src_csv.is_file():
        print(f"tidying {src_csv}")
        text = src_csv.read_text(encoding="utf-8")
    elif src_csv.is_file() and src_csv.stat().st_size >= MIN_BYTES and not args.force:
        print(f"re-tidying cached {src_csv}")
        text = src_csv.read_text(encoding="utf-8")
    elif args.fetch:
        text = _fetch()
        src_csv.parent.mkdir(parents=True, exist_ok=True)
        src_csv.write_text(text, encoding="utf-8")
        print(f"wrote {src_csv} ({len(text)} bytes)")
    elif args.force:
        raise SystemExit("refetch needs --fetch (or pass the CSV via --csv)")
    else:
        raise SystemExit(
            f"no SCImago CSV to tidy. Download the journal export in a "
            f"browser and pass it: --csv <downloaded.csv>\n"
            f"  (or try the blocked-by-Cloudflare auto-fetch with --fetch)\n"
            f"  export URL: {CSV_URL}"
        )

    journals = tidy_csv(text)
    src_csv.parent.mkdir(parents=True, exist_ok=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8") as out:
        for rec in journals:
            out.write(json.dumps(rec) + "\n")
    with_sjr = sum(1 for j in journals if j["sjr"] is not None)
    print(f"{len(journals)} journals tidied -> {dst} "
          f"({with_sjr} with an SJR score)")


if __name__ == "__main__":
    main()
