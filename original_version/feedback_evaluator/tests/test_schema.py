"""Schema-lock tests for the three main pipeline outputs.

The intent is a regression gate, not a type checker: if a field on an
`evaluations.jsonl` record, an `embeddings.jsonl` row, or an
`overlap_report.json` section is renamed, removed, or the section shape
changes, one of these tests fails on the next `make test`.

Each schema pins the exact key set (jsonschema `required` +
`additionalProperties: false`) plus a loose type per field. A rename
trips it twice (new name unexpected, old name missing); a removed field
trips `required`; an added field trips `additionalProperties`.

Validated in memory (the same dicts/dicts-of-dicts the stages serialise),
so no artefact file has to exist.
"""

import dataclasses

import jsonschema

from feedback_evaluator import compare
from feedback_evaluator.evaluator import EvaluationRecord
from feedback_evaluator.embedding import EmbeddingRecord

# type-name -> jsonschema type. None/nullability is handled per field.
_TYPE = {str: "string", int: "integer", float: "number"}


def _t(python_type, nullable: bool = True) -> dict:
    """A jsonschema type constraint; nullable allows null too (most of
    these fields are optional and serialise to null)."""
    allowed = _TYPE[python_type]
    return {"type": [allowed, "null"]} if nullable else {"type": allowed}


# ---------------------------------------------------------------- feedback record
def _eval_record_schema() -> dict:
    # must stay in sync with EvaluationRecord's fields (the lock)
    return {
        "type": "object",
        "additionalProperties": False,
        "required": sorted(
            f.name for f in dataclasses.fields(EvaluationRecord)
        ),
        "properties": {
            "paper_id": _t(str, False),
            "doi": _t(str),
            "prompt_id": _t(str),
            "feedback_id": _t(str, False),
            "feedback": _t(str, False),
            "originality_score": _t(float),
            "overall_paper_score": _t(float),
            "impact_score": _t(float),
            "prompt_title": _t(str),
            "model": _t(str, False),
            "created_at": _t(str, False),
            "citations": _t(int),
            "journal": _t(str),
            "journal_sjr": _t(float),
            "journal_sjr_quartile": _t(int),
            "journal_category": _t(str),
            "warnings": {"type": ["array", "null"]},
            "format_issues": {"type": ["array", "null"]},
        },
    }


def test_evaluation_record_schema():
    rec = EvaluationRecord(
        paper_id="p1",
        doi="10.1/x",
        prompt_id="P1",
        feedback_id="p1-P1",
        feedback="the text",
        originality_score=3,
        overall_paper_score=4,
        impact_score=5,
        prompt_title="Rate",
        model="partner",
        created_at="2025-01-01",
        citations=10,
        journal="Physical Review Letters",
        journal_sjr=2.79,
        journal_sjr_quartile=1,
        journal_category="Physics, nuclear",
    )
    jsonschema.validate(dataclasses.asdict(rec), _eval_record_schema())


# ---------------------------------------------------------------- embedding row
def _embed_record_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": sorted(
            f.name for f in dataclasses.fields(EmbeddingRecord)
        ),
        "properties": {
            "id": _t(str, False),
            "paper": _t(str, False),
            "feedback_id": _t(str, False),
            "prompt_id": _t(str),
            "doi": _t(str),
            "text": _t(str, False),
            "originality_score": _t(float),
            "overall_paper_score": _t(float),
            "impact_score": _t(float),
            "citations": _t(int),
            "journal": _t(str),
            "journal_sjr": _t(float),
            "journal_sjr_quartile": _t(int),
            "journal_category": _t(str),
            "model": _t(str, False),
            "dim": _t(int, False),
            "vector": {"type": "array"},
        },
    }


def _embed_row(i: int, journal: str | None) -> EmbeddingRecord:
    """A minimal valid row; i varies the vector so a few are produced (the
    '1-3 rows' the jsonl holds)."""
    return EmbeddingRecord(
        id=f"p1#f{i}",
        paper="p1",
        feedback_id=f"f{i}",
        prompt_id="P1",
        doi="10.1/x",
        text=f"row {i} text",
        originality_score=None,
        overall_paper_score=None,
        impact_score=3.0,
        citations=4,
        journal=journal,
        journal_sjr=2.0 if journal else None,
        journal_sjr_quartile=1 if journal else None,
        journal_category="Cat" if journal else None,
        model="partner",
        dim=2,
        vector=[float(i), 1.0],
    )


def test_embedding_row_schema():
    schema = _embed_record_schema()
    # a couple of rows, including one with a null journal (arXiv-only)
    for row in (
        _embed_row(1, "Physical Review Letters"),
        _embed_row(2, None),
    ):
        jsonschema.validate(dataclasses.asdict(row), schema)


# ---------------------------------------------------------------- overlap report
def _report_schema() -> dict:
    """The top-level report contract. Wrapped sections are
    {meta, values}; unit_pairs and the id lists are bare."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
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
        ],
        "properties": {
            "created_at": _t(str, False),
            "paper_ids": {"type": "array"},
            "chain_ids": {"type": "array"},
            "papers_dois": {"type": "object"},
            "scope": _t(str, False),
            "n_pairs": _t(int, False),
            "unit_pairs": {"type": "array"},
            "cosine_stats": {"type": "object"},
            "cosine_split": {"type": "object"},
            "paper_pairs": {"type": "object"},
            "papers": {"type": "object"},
            "journals": {"type": "object"},
            "units": {"type": "object"},
        },
    }


# Exact key set per row. Every key is required EXCEPT the papers coherence
# keys below (see _PAPERS_OPTIONAL_KEYS). We lock the key *set*, not per-field
# types — many fields are nullables over float/int/str, and the point of this
# test is to catch a rename/removal, which a set lock catches: a rename trips
# `required` (old key gone) *and* `additionalProperties` (new key unexpected).
# `True` is jsonschema's "any value" schema — we're not checking the value.
_ROW_KEYS = {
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
        # pair_impact() tacks these on (compare.py)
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
    # base keys every paper row has; the intra_* coherence keys appear only
    # for papers with >= 2 units (compare.py), so they're allowed-not-required
    "papers": [
        "paper",
        "chain",
        "units",
        "avg_llm_impact",
        "citations",
        "journal",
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
_PAPERS_OPTIONAL_KEYS = [
    "intra_paper_mean",
    "intra_paper_max",
    "mean_closest_neighbor",
]


def _section_row_schema(name: str) -> dict:
    required = _ROW_KEYS[name]
    allowed = list(required) + (
        _PAPERS_OPTIONAL_KEYS if name == "papers" else []
    )
    return {
        "type": "object",
        "additionalProperties": False,
        "required": sorted(required),
        "properties": {k: True for k in allowed},
    }


def _report() -> dict:
    records = [
        _rec_with_journal("p1#P1", "p1", [1.0, 0.0]),
        _rec_with_journal("p1#P2", "p1", [1.0, 0.1]),
        _rec_with_journal("p2#P1", "p2", [0.0, 1.0]),
    ]
    return compare.build_report(records)


def _rec_with_journal(rid, paper, vec):
    return {
        "id": rid,
        "paper": paper,
        "doi": f"10.1/{paper}",
        "prompt_id": rid.split("#")[1],
        "impact_score": 4.0,
        "originality_score": 3.0,
        "overall_paper_score": 3.0,
        "citations": 10,
        "vector": vec,
        "journal": "Physical Review Letters",
        "journal_sjr": 2.79,
        "journal_sjr_quartile": 1,
        "journal_category": "Physics, nuclear",
    }


def test_overlap_report_top_level_schema():
    rep = _report()
    jsonschema.validate(rep, _report_schema())
    # the wrapped-section contract: every documented section is {meta, values}
    # and its meta self-documents via a "section" line. The four list-valued
    # sections hold their rows under values; the two stat sections hold a dict.
    list_sections = ("paper_pairs", "papers", "journals", "units")
    dict_sections = ("cosine_stats", "cosine_split")
    for name in list_sections + dict_sections:
        section = rep[name]
        assert set(section.keys()) == {"meta", "values"}, name
        assert isinstance(section["meta"], dict)
        assert "section" in section["meta"]
    for name in list_sections:
        assert isinstance(rep[name]["values"], list), name
    for name in dict_sections:
        assert isinstance(rep[name]["values"], dict), name
    assert isinstance(rep["unit_pairs"], list)


def test_overlap_report_row_schemas():
    rep = _report()
    # unit_pairs is a bare list; the wrapped sections live under `.values`
    pools = {
        "unit_pairs": rep["unit_pairs"],
        "units": rep["units"]["values"],
        "papers": rep["papers"]["values"],
        "journals": rep["journals"]["values"],
    }
    for name, rows in pools.items():
        assert rows, f"{name}: expected at least one row to validate"
        schema = _section_row_schema(name)
        for row in rows:
            jsonschema.validate(row, schema)
    # the papers fixture has p1 (2 units -> coherence keys) and p2 (1 unit ->
    # none), so both the required-only and required+optional shapes were just
    # validated; assert the asymmetry is real so a regression can't sneak in.
    papers = {row["paper"]: row for row in rep["papers"]["values"]}
    assert set(papers["p1"]) - set(_ROW_KEYS["papers"]) == set(
        _PAPERS_OPTIONAL_KEYS
    )
    assert not (set(papers["p2"]) - set(_ROW_KEYS["papers"]))
