"""Schema-lock tests for the pipeline outputs.

The intent is a regression gate, not a type checker: if a field on an
``evaluations.jsonl`` record, an ``embeddings.jsonl`` row, an annotated
catalog row, or an ``overlap_report.json`` section is renamed, removed,
or the section shape changes, one of these tests fails on the next
``make test``.

Each schema pins the exact key set (jsonschema ``required`` +
``additionalProperties: false``) plus a loose type per field. A rename
trips it twice (new name unexpected, old name missing); a removed field
trips ``required``; an added field trips ``additionalProperties``.

Validated in memory (the same dicts the stages serialise), so no
artifact file has to exist.
"""

import dataclasses

import jsonschema

from feedback_evaluator import compare
from feedback_evaluator.schema import (
    AnnotatedPaper,
    EmbeddingRecord,
    EvaluationRecord,
    REPORT_SECTION_ROW_KEYS,
    REPORT_TOP_KEYS,
)

# type-name -> jsonschema type. None/nullability is handled per field.
_TYPE = {str: "string", int: "integer", float: "number"}


def _t(python_type, nullable: bool = True) -> dict:
    """A jsonschema type constraint; nullable allows null too (most
    fields are optional and serialise to null)."""
    allowed = _TYPE[python_type]
    return {"type": [allowed, "null"]} if nullable else {"type": allowed}


# ---------------------------------------------------------------- annotate
def _annotated_schema() -> dict:
    # must stay in sync with AnnotatedPaper's fields (the lock)
    return {
        "type": "object",
        "additionalProperties": False,
        "required": sorted(f.name for f in dataclasses.fields(AnnotatedPaper)),
        "properties": {
            "paper_id": _t(str, False),
            "chain": _t(str, False),
            "version": _t(str, False),
            "version_position": _t(int, False),
            "n_versions": _t(int, False),
            "title": _t(str),
            "authors": _t(str),
            "abstract": _t(str),
            "doi": _t(str),
            "journal_ref": _t(str),
            "pdf_path": _t(str),
            "s2": {"type": ["object", "null"]},
            "s2_match": _t(str),
            "s2_retrieved_at": _t(str),
            "citation_count": _t(int),
            "journal": _t(str),
            "journal_sjr": _t(float),
            "journal_sjr_quartile": _t(int),
            "journal_category": _t(str),
            "journal_citescore": _t(float),
            "journal_citescore_percentile": _t(float),
            "journal_citescore_rank": _t(int),
            "journal_citescore_rank_total": _t(int),
            "journal_citescore_category": _t(str),
        },
    }


def test_annotated_row_schema():
    with_s2 = AnnotatedPaper(
        paper_id="2208.00500v2",
        chain="2208.00500",
        version="v2",
        version_position=2,
        n_versions=2,
        title="A title",
        authors="A Author",
        abstract="Abstract.",
        doi="10.1007/JHEP02(2023)028",
        journal_ref="JHEP 02 (2023) 028",
        pdf_path="/data/pdfs/2208.00500v2.pdf",
        s2={"paperId": "abc", "venue": "JHEP", "citationCount": 42},
        s2_match="doi",
        s2_retrieved_at="2026-01-01T00:00:00+00:00",
        citation_count=42,
        journal="Journal of High Energy Physics",
        journal_sjr=4.82,
        journal_sjr_quartile=1,
        journal_category="Physics, nuclear",
        journal_citescore=12.4,
        journal_citescore_percentile=99.0,
        journal_citescore_rank=3,
        journal_citescore_rank_total=214,
        journal_citescore_category="Nuclear Physics and Energy",
    )
    no_match = AnnotatedPaper(
        paper_id="1505.04951v1",
        chain="1505.04951",
        version="v1",
        version_position=1,
        n_versions=2,
    )
    schema = _annotated_schema()
    for row in (with_s2, no_match):
        jsonschema.validate(dataclasses.asdict(row), schema)


# ---------------------------------------------------------------- eval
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
        paper_id="2208.00500v1",
        doi="10.1007/JHEP02(2023)028",
        prompt_id="P1",
        feedback_id="2208.00500v1-P1",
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


# ---------------------------------------------------------------- embed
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
    """A minimal valid row; i varies the vector so a few are produced
    (the '1-3 rows' the jsonl holds)."""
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


# ---------------------------------------------------------------- compare
def _report_schema() -> dict:
    """The top-level report contract. ``REPORT_TOP_KEYS`` is the lock:
    every key is required (the list, not the code, is the source of
    truth for what the report contains). Wrapped sections are
    {meta, values}; unit_pairs is bare."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": sorted(REPORT_TOP_KEYS),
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


# Exact key set per row. Every key is required EXCEPT the papers
# coherence keys (the ``papers_optional`` lock): those appear only for
# papers with >= 2 units, so they're allowed-not-required and get their
# own lock so a rename trips the required-only AND the optional set.
# `True` is jsonschema's "any value" schema — not checking values here.
_ROW_KEYS: dict[str, list[str]] = {
    name: list(keys)
    for name, keys in REPORT_SECTION_ROW_KEYS.items()
    if name != "papers"
}
_ROW_KEYS["papers"] = list(
    REPORT_SECTION_ROW_KEYS["papers"]
    + REPORT_SECTION_ROW_KEYS["papers_optional"]
)


def _section_row_schema(name: str) -> dict:
    required = list(REPORT_SECTION_ROW_KEYS[name])
    if name == "papers":
        required = required + list(REPORT_SECTION_ROW_KEYS["papers_optional"])
    return {
        "type": "object",
        "additionalProperties": False,
        "required": sorted(REPORT_SECTION_ROW_KEYS[name]),
        "properties": {k: True for k in required},
    }


def _embedded_record(
    id,
    paper,
    vec,
    doi=None,
    prompt_id=None,
    impact=4.0,
    originality=3.0,
    overall=3.0,
    citations=10,
    journal=None,
):
    """An embeddings.jsonl shape record (what compare reads)."""
    return {
        "id": id,
        "paper": paper,
        "doi": doi,
        "prompt_id": prompt_id,
        "impact_score": impact,
        "originality_score": originality,
        "overall_paper_score": overall,
        "citations": citations,
        "vector": vec,
        "journal": journal,
        "journal_sjr": 2.79 if journal else None,
        "journal_sjr_quartile": 1 if journal else None,
        "journal_category": "Physics, nuclear" if journal else None,
    }


def _report() -> dict:
    records = [
        _embedded_record(
            "p1#P1", "p1", [1.0, 0.0], journal="Physical Review Letters"
        ),
        _embedded_record(
            "p1#P2", "p1", [1.0, 0.1], journal="Physical Review Letters"
        ),
        _embedded_record("p2#P1", "p2", [0.0, 1.0]),
    ]
    return compare.build_report(records)


def test_overlap_report_top_level_schema():
    rep = _report()
    jsonschema.validate(rep, _report_schema())
    # the wrapped-section contract: every documented section is
    # {meta, values} and its meta self-documents via a "section" line.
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
    # the papers fixture has p1 (2 units -> coherence keys) and p2 (1
    # unit -> none), so both the required-only and required+optional
    # shapes were just validated; assert the asymmetry is real so a
    # regression can't sneak in.
    papers = {row["paper"]: row for row in rep["papers"]["values"]}
    optional = REPORT_SECTION_ROW_KEYS["papers_optional"]
    assert set(papers["p1"]) - set(REPORT_SECTION_ROW_KEYS["papers"]) == (
        set(optional)
    )
    assert not (set(papers["p2"]) - set(REPORT_SECTION_ROW_KEYS["papers"]))


def test_paper_pairs_rows_match_meta_contract():
    # the paper_pairs rows carry the keys _SECTION_META documents —
    # locked here separately from the meta string so a field the meta
    # promises but the row drops (or vice versa) is a visible mismatch.
    rep = _report()
    meta_keys = set(compare._SECTION_META["paper_pairs"])
    meta_keys.discard("section")
    row_keys = set(rep["paper_pairs"]["values"][0])
    assert row_keys == {
        "paper_a",
        "paper_b",
        "doi_a",
        "doi_b",
        "same_chain",
        "chain",
        "avg_llm_impact_a",
        "avg_llm_impact_b",
        "avg_x_llm_impact",
        "human_impact_a",
        "human_impact_b",
        "x_human_impact",
        "mean_cosine",
        "total_human_impact",
    }
    assert meta_keys <= row_keys
