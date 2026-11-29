"""``feedback_evaluator annotate`` — make the sampled papers analysable.

The cleaning scripts (bash, in the Makefile) each do one thing: tidy the
SCImago CSV, sample version chains, expand each chain to one row per
version, download the PDFs. This stage is what turns those rows into the
*annotated catalog* the rest of the pipeline joins against:

  1. ``s2``       — one batched Semantic Scholar lookup per chain (DOI
                    first, arXiv id for the misses): the citation count
                    (the human-side "impact") and the venue string.
  2. ``journal``  — a table join of each paper's venue onto the tidied
                    SCImago row: journal / journal_sjr /
                    journal_sjr_quartile / journal_category.
  3. normalize    — the row is squashed to ``AnnotatedPaper``: the
                    snapshot's bookkeeping columns (versions list, pdf
                    diagnostics, submitter, ...) are dropped, what the
                    study needs is kept, and the chain metadata
                    (chain / version / version_position / n_versions)
                    lands on the row verbatim.

The chain fields are *metadata only*: compare and the plots may use
them to show that two papers are versions of one arXiv paper, but no
stage acts on them. The papers are otherwise evaluated independently,
and this is the one place their connection to each other is recorded.

Output: the annotated catalog (JSONL, one ``AnnotatedPaper`` per paper)
plus a ``*.manifest.json`` run summary. The join key for eval downstream
is ``paper_id`` == the PDF file stem (``<chain><version>``).
"""

from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path

from . import journal, s2
from .common import (
    coerce_int,
    dump_json,
    dump_jsonl,
    read_jsonl,
    utc_now_iso,
    write_text_atomic,
)
from .schema import AnnotatedPaper

_VERSION_RE = re.compile(r"^v\d+$")


def safe_chain(chain: str) -> str:
    """The chain id as it appears in a file name: old-style arXiv ids
    contain a slash (``hep-th/9901001``), which the downloader
    replaces, so the paper file stem does not carry one either."""
    return chain.replace("/", "_")


def _str_or_none(value) -> str | None:
    """``""`` and whitespace-only become None (a missing optional field),
    everything else is the string verbatim."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def annotate_row(
    row: dict,
    match: tuple,
    by_title: dict[str, dict],
    cs_by_title: dict[str, dict] | None = None,
) -> AnnotatedPaper:
    """One expanded cleaning row -> an ``AnnotatedPaper``.

    ``match`` is the S2 lookup result for the row's chain:
    ``(how, s2_object)`` or ``(None, None)`` when S2 had no record.
    ``by_title`` is the SCImago table keyed by normalized venue title, and
    ``cs_by_title`` the (optional) CiteScore table on the same key; either
    left unset simply leaves its venue fields null.
    """
    chain = row.get("chain_id") or row.get("id")
    version = row.get("version")
    how, s2_obj = match
    jf = journal.journal_fields(row, by_title)  # also fills on a null venue
    cf = journal.citescore_fields(row, cs_by_title or {})  # independent join
    # paper_id is assigned once, by expand (the PDF file stem); adopt it
    # rather than recomputing so it is uniform across the pipeline
    paper_id = row.get("paper_id") or f"{safe_chain(str(chain))}{version}"

    return AnnotatedPaper(
        paper_id=paper_id,
        chain=str(chain),
        version=version,
        version_position=coerce_int(row.get("chain_position")),
        n_versions=coerce_int(row.get("chain_length")),
        title=_str_or_none(row.get("title")),
        authors=_str_or_none(row.get("authors")),
        abstract=_str_or_none(row.get("abstract")),
        doi=_str_or_none(row.get("doi")),
        journal_ref=_str_or_none(row.get("journal-ref")),
        pdf_path=_str_or_none(row.get("pdf_path")),
        s2=s2_obj,
        s2_match=how,
        s2_retrieved_at=utc_now_iso() if how else None,
        citation_count=coerce_int((s2_obj or {}).get("citationCount")),
        journal=jf["journal"],
        journal_sjr=jf["journal_sjr"],
        journal_sjr_quartile=jf["journal_sjr_quartile"],
        journal_category=jf["journal_category"],
        journal_citescore=cf["journal_citescore"],
        journal_citescore_percentile=cf["journal_citescore_percentile"],
        journal_citescore_rank=cf["journal_citescore_rank"],
        journal_citescore_rank_total=cf["journal_citescore_rank_total"],
        journal_citescore_category=cf["journal_citescore_category"],
    )


def is_paper_row(row: dict) -> bool:
    """A row the pipeline can work with: a chain id and a ``v<N>``
    version (the version comes verbatim from the arXiv snapshot, so a
    missing-or-malformed one is a bad source row)."""
    chain = row.get("chain_id") or row.get("id")
    version = row.get("version")
    return (
        bool(chain)
        and isinstance(version, str)
        and bool(_VERSION_RE.match(version))
    )


def run(
    *,
    papers: str | Path,
    out: str | Path,
    journals: str | Path | None = None,
    citescore: str | Path | None = None,
    use_s2: bool = True,
    log=print,
) -> int:
    """Annotate the expanded paper rows. 0 on success, 1 on failure.

    With ``use_s2`` the S2 lookup runs (network); otherwise the rows keep
    null citations / s2 — useful for re-cleaning an already-enriched file
    or for offline testing.
    """
    papers_path = Path(papers)
    if not papers_path.is_file():
        log(f"error: catalogue not found: {papers_path}")
        return 1
    rows = [r for r in read_jsonl(papers_path) if is_paper_row(r)]

    by_title: dict[str, dict] = {}
    if journals is not None:
        journals_path = Path(journals)
        if not journals_path.is_file():
            log(f"error: journals table not found: {journals_path}")
            return 1
        by_title = journal.load_journals(journals_path)
        log(f"{len(by_title)} journals loaded")
    else:
        log("warning: no --journals table; venue matches will be null")

    cs_by_title: dict[str, dict] = {}
    if citescore is not None:
        cs_path = Path(citescore)
        if not cs_path.is_file():
            log(f"error: citescore table not found: {cs_path}")
            return 1
        cs_by_title = journal.load_citescore(cs_path)
        log(f"{len(cs_by_title)} citescore journals loaded")
    else:
        log("warning: no --citescore table; its venue fields will be null")

    if use_s2:
        log(
            f"S2 lookup: {len({r.get('chain_id') or r.get('id') for r in rows})} chain(s)"
        )
        matches = s2.enrich(rows, log=log)
    else:
        matches = {
            (r.get("chain_id") or r.get("id")): (None, None) for r in rows
        }

    annotated = [
        annotate_row(
            row,
            matches.get(row.get("chain_id") or row.get("id"), (None, None)),
            by_title,
            cs_by_title,
        )
        for row in rows
    ]

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(out_path, dump_jsonl(asdict(r) for r in annotated))
    manifest = {
        "created_at": utc_now_iso(),
        "papers": len(annotated),
        "matched_s2": sum(1 for r in annotated if r.s2_match),
        "with_citations": sum(
            1 for r in annotated if r.citation_count is not None
        ),
        "with_venue": sum(1 for r in annotated if r.journal),
        "with_citescore": sum(1 for r in annotated if r.journal_citescore),
    }
    write_text_atomic(
        out_path.with_suffix(".manifest.json"), dump_json(manifest)
    )
    log(f"annotated {len(annotated)} paper(s) -> {out_path}")
    log(
        f"  s2 matched {manifest['matched_s2']}; "
        f"citations {manifest['with_citations']}; "
        f"venue {manifest['with_venue']}; "
        f"citescore {manifest['with_citescore']}"
    )
    return 0
