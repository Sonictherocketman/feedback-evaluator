"""SCImago journal matching: map a paper's venue to its SJR metrics.

The SCImago SJR ranking is one CSV (tidied to JSONL by
``scripts/tidy-scimago-journals.py``). Matching is by *normalized title*
(lowercase, alnum+spaces) between the paper's venue — S2's ``venue`` field,
falling back to the arXiv ``journal-ref`` — and the SCImago ``title``. S2
sometimes abbreviates a venue ("Phys. Rev. Lett.") that SCImago spells out
("Physical Review Letters"); those miss, and we count the misses so the join's
coverage is visible, not silent.

A matched paper gets ``journal`` / ``journal_sjr`` / ``journal_sjr_quartile``
/ ``journal_category`` (a venue-level constant); an unmatched one gets all
four null but keeps its venue string under ``journal`` is *not* set — only a
matched SCImago row counts as a journal, so a null ``journal`` means "no venue
or venue absent from the SCImago table".
"""

from __future__ import annotations

from .common import read_jsonl

# editorial suffixes S2 tacks onto a venue that SCImago does not list
# ("Phys. Rev. Lett. (Printed ed.)"); dropped before matching.
_EDITION_SUFFIXES = (
    "printed ed",
    "online ed",
    "print edition",
    "online edition",
    "print version",
)


def normalize_venue(title: str | None) -> str:
    """The venue-match key: lowercase, letters/digits/spaces only.

    Used on *both* sides (SCImago title and the paper's venue) so the
    comparison is case- and punctuation-insensitive."""
    return "".join(
        ch for ch in (title or "").lower() if ch.isalnum() or ch.isspace()
    ).strip()


def variants(venue: str) -> list[str]:
    """Yield the venue's match keys, most-specific first: as-is, then with
    a trailing parenthetical and a trailing editorial suffix stripped."""
    keys = [normalize_venue(venue)]
    base = venue
    if "(" in base:  # drop a trailing "(Printed ed.)" etc.
        base = base[: base.rindex("(")].strip()
    for suffix in _EDITION_SUFFIXES:  # also handle the un-parenthesized form
        if base.lower().endswith(suffix):
            base = base[: -len(suffix)].strip()
    if base and normalize_venue(base) not in keys:
        keys.append(normalize_venue(base))
    return [k for k in keys if k]


def load_journals(path) -> dict[str, dict]:
    """The tidied SCImago JSONL keyed by normalized title (the join key)."""
    by_title: dict[str, dict] = {}
    for j in read_jsonl(path):
        key = normalize_venue(j.get("title"))
        if key:
            by_title[key] = j
    return by_title


def load_citescore(path) -> dict[str, dict]:
    """The tidied CiteScore JSONL keyed by normalized venue title — the
    *same* join key as ``load_journals``, so a venue matched against either
    table uses an identical key and the two joins stay in sync."""
    cs_by_title: dict[str, dict] = {}
    for rec in read_jsonl(path):
        key = normalize_venue(rec.get("title"))
        if key:
            cs_by_title[key] = rec
    return cs_by_title


def _venue(record: dict) -> str:
    """A paper's venue string for the (shared) venue joins: S2's ``venue``
    field, else the arXiv ``journal-ref``. Both the SCImago and CiteScore
    joins key off this same string, so it is factored out of either."""
    s2 = record.get("s2") or {}
    return (s2.get("venue") or record.get("journal-ref") or "").strip()


def journal_fields(record: dict, by_title: dict[str, dict]) -> dict:
    """The SCImago metrics for one paper record.

    ``record`` is an S2-matched expanded row (has ``s2``); its venue is S2's
    ``venue`` field, else the arXiv ``journal-ref``. Returns the four keys a
    row in the annotated catalog carries for this venue:

      journal, journal_sjr, journal_sjr_quartile, journal_category

    all null when the paper has no venue or the venue isn't in the table.
    Also returns ``_venue`` (the raw venue string) and ``_matched`` (bool) so
    the caller can count coverage.
    """
    venue = _venue(record)
    fields = {
        "journal": None,
        "journal_sjr": None,
        "journal_sjr_quartile": None,
        "journal_category": None,
        "_venue": venue,
        "_matched": False,
    }
    if not venue:
        return fields
    journal = next(
        (by_title[k] for k in variants(venue) if k in by_title), None
    )
    if journal is None:
        return fields
    # the best (lowest-numbered) quartile category is listed first in
    # SCImago's main sheet; that is the venue's headline category
    fields["journal"] = journal.get("title")
    fields["journal_sjr"] = journal.get("sjr")
    fields["journal_sjr_quartile"] = journal.get("sjr_quartile")
    categories = journal.get("categories") or []
    fields["journal_category"] = categories[0] if categories else None
    fields["_matched"] = True
    return fields


def citescore_fields(record: dict, cs_by_title: dict[str, dict]) -> dict:
    """The CiteScore metrics for one paper record.

    Mirrors ``journal_fields``: ``record`` supplies the venue string (via
    ``_venue``), matched against ``cs_by_title`` (the tidied CiteScore JSONL)
    on the same normalized key. Returns the five keys an annotated row
    carries for CiteScore — ``journal_citescore`` / ``_percentile`` /
    ``_rank`` / ``_rank_total`` / ``_category`` — all null when the venue is
    absent from the export, plus ``_matched`` (bool) for a coverage count.
    The two joins are deliberately independent: a venue can be in SCImago and
    not in the top-1000 CiteScore sheet (e.g. a preprint venue, or one that
    only made the SCImago ranking), and vice versa.
    """
    venue = _venue(record)
    fields = {
        "journal_citescore": None,
        "journal_citescore_percentile": None,
        "journal_citescore_rank": None,
        "journal_citescore_rank_total": None,
        "journal_citescore_category": None,
        "_matched": False,
    }
    if not venue:
        return fields
    cs = next(
        (cs_by_title[k] for k in variants(venue) if k in cs_by_title), None
    )
    if cs is None:
        return fields
    fields["journal_citescore"] = cs.get("citescore")
    fields["journal_citescore_percentile"] = cs.get("percentile")
    fields["journal_citescore_rank"] = cs.get("rank")
    fields["journal_citescore_rank_total"] = cs.get("rank_total")
    fields["journal_citescore_category"] = cs.get("subject")
    fields["_matched"] = True
    return fields
