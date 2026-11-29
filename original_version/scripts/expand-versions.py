#!/usr/bin/env python3
"""Turn the sampled chains into one record per version, ready to download.

Reads the S2-annotated chains (one record per paper) and writes one
record per version of each paper. Each output record keeps the shared
paper metadata (title, authors, doi, citation count) and adds:
  chain_id        the base arXiv id, so versions of the same paper
                  can be grouped later
  version         e.g. "v3"
  chain_position  1-based position of this version in the paper
  chain_length    how many versions the paper has

It also sets each record's `versions` list to just that one version, so
fetch-pdfs.py downloads exactly the right file with no changes.

Filters (applied here once, so the R scripts don't have to re-check):
  --min-versions N  default 3; drop papers with fewer versions (match
                    the sampler, which biases the data to 3+ so the
                    version axis is real, not a single v1-v2 point)
  --min-citations N default 0; drop papers cited fewer than N times
  citations are required by default; --no-require-citations drops
  that (keeps papers S2 gave no citation count for)

Usage:
  python expand-versions.py SRC_chains.jsonl DST_versions.jsonl [options]
"""
import argparse
import json
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--min-versions", type=int, default=3,
                   help="drop chains with fewer versions (default 3; "
                        "keep it at the sampler's floor so both stages "
                        "state the same invariant)")
    p.add_argument("--min-citations", type=int, default=0)
    p.add_argument("--require-citations", action="store_true", default=True,
                   help="drop papers with no citation count (default)")
    p.add_argument("--no-require-citations",
                   dest="require_citations", action="store_false")
    args = p.parse_args()

    n_chains = 0
    n_dropped = {}
    rows = []
    with open(args.src, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            n_chains += 1
            if not rec.get("id"):
                n_dropped["no_id"] = n_dropped.get("no_id", 0) + 1
                continue
            vs = rec.get("versions") or []
            if len(vs) < args.min_versions:
                n_dropped["short"] = n_dropped.get("short", 0) + 1
                continue
            cit = rec.get("citation_count")
            if args.require_citations and cit is None:
                n_dropped["no_citations"] = n_dropped.get("no_citations", 0) + 1
                continue
            if cit is not None and cit < args.min_citations:
                n_dropped["low_citations"] = n_dropped.get("low_citations", 0) + 1
                continue

            chain_id = rec["id"]
            for pos, v in enumerate(vs, 1):
                ver = v["version"]
                out = dict(rec)
                out["chain_id"] = chain_id
                out["version"] = ver
                out["chain_position"] = pos
                out["chain_length"] = len(vs)
                # only this version, so the downloader fetches exactly this
                out["versions"] = [v]
                rows.append(out)

    Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    with open(args.dst, "w", encoding="utf-8") as out:
        for r in rows:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")

    dropped_str = ", ".join(f"{k}={v}" for k, v in sorted(n_dropped.items()))
    print(f"{n_chains} chains -> {len(rows)} version rows "
          f"({dropped_str or 'none dropped'}) -> {args.dst}", file=sys.stderr)


if __name__ == "__main__":
    main()
