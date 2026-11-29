"""The pipeline's output records: the exact field sets, locked.

Each stage of the pipeline stores one of these per row:

* ``annotate``  writes the annotated catalog (JSONL, one paper row)
* ``eval``      stores each (paper, prompt) result in an ``EvaluationRecord``
* ``embed``     stores each unit's vector in an ``EmbeddingRecord``
* ``compare``   stores the ``overlap_report.json`` (row shapes in ``compare``)

``tests/test_schema.py`` pins the exact key set of each via jsonschema
(``required`` + ``additionalProperties: false``), so renaming a field
trips the test the next time it runs. If you change a record here,
change the test at the same time — the lock is the point.

These are the pipeline's data contract. Keep them flat (one level of
dicts only for ``s2`` / ``journal``), keep every field nullable where
a paper genuinely may lack the value, and keep field order matching the
docstrings so the stored JSONL reads naturally.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# --------------------------------------------------------------------------
# annotate: the annotated catalog row
# --------------------------------------------------------------------------


@dataclass
class AnnotatedPaper:
    """One row of ``data/catalog/papers-annotated.jsonl``.

    The annotated catalog is the single join for everything downstream:
    eval reads doi/citations/journal off this row and writes them onto
    the ``EvaluationRecord``. The annotate stage enriches a sampled /
    expanded paper (the fields from the cleaning scripts, plus S2 and
    the SCImago join) into this shape.

    The chain fields (``chain``* / ``version`` / ``version_position`` /
    ``n_versions``) are metadata only — compare and the R scripts may use
    them to *display* that two papers are versions of one arXiv paper,
    but no analysis acts on them (per the study's scope: papers are
    evaluated independently, chain membership is recorded for later
    use in plotting).
    """

    # identity
    paper_id: str  # "<chain><version>", the file stem e.g. "2208.00500v1"
    chain: str  # the base arXiv id, e.g. "2208.00500"
    version: str  # "v1", "v2", ...
    version_position: int  # 1-based position of this version in the chain
    n_versions: int  # how many versions the chain has
    # bibliographic (from the arXiv snapshot; a paper's paper-level values,
    # shared by every version row of its chain)
    title: str | None = None
    authors: str | None = None
    abstract: str | None = None
    doi: str | None = None
    journal_ref: str | None = None
    pdf_path: str | None = None  # set by the download stage
    # the S2 enrichment (whole response object; null if no match). s2_match
    # is how the lookup resolved: "doi", "arxiv", or None.
    s2: dict[str, Any] | None = None
    s2_match: str | None = None
    s2_retrieved_at: str | None = None
    citation_count: int | None = None
    # the SCImago join (null when no venue / venue missing from the table)
    journal: str | None = None
    journal_sjr: float | None = None
    journal_sjr_quartile: int | None = None
    journal_category: str | None = None
    # the CiteScore (Elsevier) join: the journal's current CiteScore and its
    # ranking. Matched on the same venue string as SCImago, independently — a
    # venue may be in one table and not the other. The ``_rank`` /
    # ``_rank_total`` pair is the "1/428" within its CiteScore subject
    # category; ``_percentile`` is the top-percentile (99.0 == beats 99%,
    # higher is better); ``_category`` is that subject. All null when the
    # venue is absent from the CiteScore export (arXiv-only, or not in the
    # top-1000 source sheet).
    journal_citescore: float | None = None
    journal_citescore_percentile: float | None = None
    journal_citescore_rank: int | None = None
    journal_citescore_rank_total: int | None = None
    journal_citescore_category: str | None = None


# --------------------------------------------------------------------------
# eval: one (paper, prompt) result
# --------------------------------------------------------------------------


#: The three scored dimensions, in output order (the ```json block keys).
SCORE_KEYS = ("originality_score", "overall_paper_score", "impact_score")


@dataclass
class EvaluationRecord:
    """One (paper, prompt) result, as stored in ``evaluations.jsonl``.

    ``paper_id`` is the file stem the agent read (e.g. ``2208.00500v2``);
    it doubles as the key ``eval`` joins the annotated catalog by.
    ``feedback_id`` is ``<paper_id>-<prompt_id>`` and uniquely identifies
    the unit across the whole pipeline (it is the row id in the md file,
    the embed row, and a component of the compare report).

    The three ``*_score`` fields are the LLM's 0-5 rubric (see
    ``prompts/system.md``); null when the agent's response had no parseable
    scores block for that field. ``journal`` / the SCImago fields are
    paper-level constants copied from the annotated catalog row — they
    are repeated on each of the paper's unit rows so the embed stage can
    copy them onto the embeddings without a second join.
    """

    paper_id: str
    doi: str | None
    prompt_id: str
    feedback_id: str
    feedback: str
    originality_score: float | int | None
    overall_paper_score: float | int | None
    impact_score: float | int | None
    prompt_title: str | None
    model: str
    created_at: str
    # paper-level (a constant across the paper's prompts)
    citations: int | None = None
    journal: str | None = None
    journal_sjr: float | None = None
    journal_sjr_quartile: int | None = None
    journal_category: str | None = None
    # diagnostics (the pipeline logs and stores both, and keeps the
    # record either way; a strict validator can replace ``validate_feedback``
    # without touching the writer)
    warnings: list[str] = field(default_factory=list)
    format_issues: list[dict] = field(default_factory=list)


# --------------------------------------------------------------------------
# embed: one unit's vector
# --------------------------------------------------------------------------


@dataclass
class EmbeddingRecord:
    """One stored vector, aliasable back to its source evaluation.

    ``id`` is ``<paper_id>#<feedback_id>``; ``paper`` is the paper_id.
    The score / citations / journal fields are carried so ``compare`` can
    compute per-pair impact metrics without a second lookup, and so the
    report's ``units`` / ``papers`` / ``journals`` sections can read them
    without a join back into the eval file.
    """

    id: str  # "<paper_id>#<feedback_id>"
    paper: str
    feedback_id: str
    prompt_id: str | None
    doi: str | None
    text: str
    originality_score: float | int | None
    overall_paper_score: float | int | None
    impact_score: float | int | None
    citations: int | None
    journal: str | None
    journal_sjr: float | None
    journal_sjr_quartile: int | None
    journal_category: str | None
    model: str
    dim: int
    vector: list[float]


# --------------------------------------------------------------------------
# compare: the overlap report's row shapes
# --------------------------------------------------------------------------

# The report's sections (everything else the report carries is a single
# value: created_at, paper_ids, chain_ids, papers_dois, scope, n_pairs).
# Wrapped sections live under ``{meta, values}`` — meta self-documents,
# values is the data. ``unit_pairs`` is the one bare list. The ``compare``
# module wraps the values; the row schema here locks each section's rows
# so a rename in either direction trips the schema test.

#: Row-key names per wrapped section. Papers' coherence keys are
#: optional — they only appear for papers with >= 2 units — so the test
#: allows (but does not require) them; a rename trips ``required`` on the
#: base key set and the optional set separately.
REPORT_SECTION_ROW_KEYS: dict[str, list[str]] = {
    "unit_pairs": [
        "a",
        "b",
        "paper_a",
        "paper_b",
        "doi_a",
        "doi_b",
        "journal_a",
        "journal_b",
        "prompt_a",
        "prompt_b",
        "same_paper",
        "same_chain",
        "chain",
        "cosine",
        # the per-pair impact metrics (see compare.pair_impact)
        "total_human_impact",
        "x_human_impact",
        "total_llm_impact",
        "x_llm_impact",
        "same_prompt",
    ],
    "units": [
        "id",
        "paper",
        "chain",
        "prompt_id",
        "llm_impact",
        "llm_originality",
        "llm_overall",
        "journal",
        "journal_sjr",
        "journal_sjr_quartile",
        "journal_category",
    ],
    # `papers` base keys; the ``intra_*`` coherence keys are
    # present only when the paper has >= 2 units.
    "papers": [
        "paper",
        "chain",
        "units",
        "avg_llm_impact",
        "citations",
        "journal",
    ],
    # `papers` optional keys (papers with >= 2 units only)
    "papers_optional": [
        "intra_paper_mean",
        "intra_paper_max",
        "mean_closest_neighbor",
    ],
    "journals": [
        "journal",
        "journal_sjr",
        "journal_sjr_quartile",
        "journal_category",
        "papers",
        "units",
    ],
}

#: Top-level report keys, plus the wrapped sections that live under the
#: ``.values`` of each. Kept here (not derived from the compare module)
#: so the test is a lock, not a mirror of the code.
REPORT_TOP_KEYS = [
    "created_at",
    "paper_ids",
    "chain_ids",
    "papers_dois",
    "scope",
    "n_pairs",
    "unit_pairs",
    "cosine_stats",
    "cosine_split",
    "paper_pairs",
    "papers",
    "journals",
    "units",
]
