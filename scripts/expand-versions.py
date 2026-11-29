#!/usr/bin/env python3
"""Turn sampled chains into one record per version, ready to download.

Reads the sampled chains (one record per paper, all of its versions) and
writes one record per version of each paper. Each output record keeps the
shared paper metadata (title, authors, doi, ...) and adds the chain
position fields:

  chain_id        the base arXiv id (the version chain the record sits in)
  version         the version this row is, e.g. "v3"
  chain_position  1-based position of this version in the chain
  chain_length    how many versions the chain has
  paper_id        "<chain><version>" (old-style slash -> _) — the PDF file
                  stem; the join key eval/fetch/annotate all use

The chain fields are metadata: they tell the pipeline (and, later, the
plots) which papers are versions of one arXiv paper, but otherwise each
row is treated as an independent paper.

It also sets each record's `versions` list to just that one version, so
fetch-pdfs.py downloads exactly the right file with no changes.

Usage:
  python3 expand-versions.py SRC_chains.jsonl DST_versions.jsonl
"""
import argparse
import json
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--min-versions", type=int, default=0,
                   help="drop chains with fewer versions (default 0: keep "
                        "all; the sampler already biases to 3+, so this is "
                        "usually a no-op)")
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
            chain_id = rec.get("id") or rec.get("chain_id")
            versions = rec.get("versions") or []
            if not chain_id or not versions:
                n_dropped["no_id_or_versions"] = (
                    n_dropped.get("no_id_or_versions", 0) + 1)
                continue
            if len(versions) < args.min_versions:
                n_dropped["short"] = n_dropped.get("short", 0) + 1
                continue
            for pos, v in enumerate(versions, 1):
                version = v.get("version")
                out = dict(rec)
                out["chain_id"] = chain_id
                out["version"] = version
                out["chain_position"] = pos
                out["chain_length"] = len(versions)
                # the PDF file stem (old-style slash -> _); the join key the
                # rest of the pipeline uses
                out["paper_id"] = f"{chain_id.replace('/', '_')}{version}"
                # only this version, so the downloader fetches exactly it
                out["versions"] = [v]
                rows.append(out)

    Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    with open(args.dst, "w", encoding="utf-8") as out:
        for r in rows:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")

    dropped = ", ".join(f"{k}={v}"
                        for k, v in sorted(n_dropped.items())) or "none"
    print(f"{n_chains} chains -> {len(rows)} version rows "
          f"(dropped: {dropped}) -> {args.dst}", file=sys.stderr)


if __name__ == "__main__":
    main()
