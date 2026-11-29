"""The annotate stage: expanded cleaning row -> AnnotatedPaper.

Tests are offline: ``use_s2=False`` (no network), and the venue join is
exercised through a small in-memory SCImago table.
"""

import json

from feedback_evaluator import annotate, journal


def _journals_table(tmp_path) -> str:
    table = [
        {
            "sourceid": "1",
            "title": "Journal of High Energy Physics",
            "issn": "1029-94",
            "sjr": 4.82,
            "sjr_quartile": 1,
            "categories": ["Physics, nuclear (Q1)"],
        },
        {
            "sourceid": "2",
            "title": "New Journal of Physics",
            "issn": "1367-2630",
            "sjr": 0.785,
            "sjr_quartile": 1,
            "categories": [
                "Physics and Astronomy (Q1)",
                "Condensed Matter Physics (Q2)",
            ],
        },
    ]
    path = tmp_path / "scimago-journals.jsonl"
    path.write_text("".join(json.dumps(j) + "\n" for j in table))
    return str(path)


def _expanded_row(**overrides) -> dict:
    """One row off the expand script (one row per version)."""
    base = {
        "id": "2208.00500",
        "chain_id": "2208.00500",
        "version": "v1",
        "chain_position": 1,
        "chain_length": 2,
        "title": "A title",
        "authors": "A Author",
        "abstract": "Abstract.",
        "doi": "10.1007/JHEP02(2023)028",
        "journal-ref": "JHEP 02 (2023) 028",
        "pdf_path": "/data/pdfs/2208.00500v1.pdf",
        # an S2 object already on the row (annotate uses the lookup result,
        # so for the offline path we pass the match in directly)
        "versions": [{"version": "v1"}],
        "pdf_status": "ok",
    }
    base.update(overrides)
    return base


def _match(s2_obj=None):
    """An (how, s2_object) tuple as s2.enrich returns."""
    return ("doi", s2_obj) if s2_obj else (None, None)


def _citescore_table(tmp_path) -> str:
    """A tiny tidied CiteScore JSONL (the tidy-citescore.py shape)."""
    table = [
        {
            "title": "Journal of High Energy Physics",
            "title_normalized": "journal of high energy physics",
            "citescore": 12.4,
            "percentile": 99.0,
            "rank": 3,
            "rank_total": 214,
            "subject": "Nuclear Physics and Energy",
        },
        {
            # a venue that is in CiteScore but NOT in the SCImago table —
            # proves the two joins are independent
            "title": "New Journal of Physics",
            "title_normalized": "new journal of physics",
            "citescore": 8.1,
            "percentile": 97.0,
            "rank": 5,
            "rank_total": 198,
            "subject": "Physics and Astronomy",
        },
    ]
    path = tmp_path / "citescore-journals.jsonl"
    path.write_text("".join(json.dumps(c) + "\n" for c in table))
    return str(path)


def test_annotate_row_matches_venue():
    njp = {
        "title": "Journal of High Energy Physics",
        "sjr": 4.82,
        "sjr_quartile": 1,
        "categories": ["Physics, nuclear (Q1)"],
    }
    by_title = {annotate.journal.normalize_venue(njp["title"]): njp}
    row = _expanded_row()
    # give the row an S2 venue that matches the table
    row["s2"] = {"venue": "Journal of High Energy Physics"}
    annotated = annotate.annotate_row(
        row, _match({"citationCount": 42, "venue": "JHEP"}), by_title
    )
    assert annotated.paper_id == "2208.00500v1"
    assert annotated.chain == "2208.00500"
    assert annotated.version == "v1"
    assert annotated.version_position == 1
    assert annotated.n_versions == 2
    assert annotated.citation_count == 42
    assert annotated.journal == "Journal of High Energy Physics"
    assert annotated.journal_sjr == 4.82
    assert annotated.journal_sjr_quartile == 1
    assert annotated.journal_category == "Physics, nuclear (Q1)"
    assert annotated.s2_match == "doi"
    # bookkeeping columns were dropped: no versions / pdf_status
    assert not hasattr(annotated, "versions")


def test_annotate_row_unmatched_venue_is_null():
    row = _expanded_row()
    row["journal-ref"] = "Some Unknown Venue"
    row["s2"] = {"venue": "Some Unknown Venue"}
    annotated = annotate.annotate_row(
        row, _match({"citationCount": 3}), {k: v for k, v in []}
    )
    # a venue that's not in the SCImago table -> null journal fields, but
    # the citation count still lands (independent of the venue join)
    assert annotated.journal is None
    assert annotated.journal_sjr is None
    assert annotated.citation_count == 3
    assert annotated.s2_match == "doi"


def test_annotate_row_no_s2_match():
    row = _expanded_row()
    annotated = annotate.annotate_row(row, (None, None), {})
    assert annotated.s2_match is None
    assert annotated.citation_count is None
    assert annotated.s2 is None
    assert annotated.s2_retrieved_at is None


def test_old_style_chain_id_is_file_safe():
    row = _expanded_row(
        id="hep-th/9901001", chain_id="hep-th/9901001", version="v3"
    )
    annotated = annotate.annotate_row(row, (None, None), {})
    # the slash is replaced so paper_id is a valid file stem
    assert annotated.paper_id == "hep-th_9901001v3"
    # the chain itself keeps its original (un-slashed-out) id
    assert annotated.chain == "hep-th/9901001"


def test_is_paper_row():
    assert annotate.is_paper_row({"id": "x", "version": "v1"})
    assert annotate.is_paper_row({"chain_id": "x", "version": "v2"})
    assert not annotate.is_paper_row({"id": "x"})  # no version
    assert not annotate.is_paper_row({"id": "x", "version": "vX"})
    assert not annotate.is_paper_row({})


# ------------------------------------------------------------- CiteScore join


def _cs_by_title():
    """The CiteScore table keyed the way load_citescore keys it."""
    rows = [
        {
            "title": "Journal of High Energy Physics",
            "citescore": 12.4,
            "percentile": 99.0,
            "rank": 3,
            "rank_total": 214,
            "subject": "Nuclear Physics and Energy",
        }
    ]
    return {journal.normalize_venue(r["title"]): r for r in rows}


def test_annotate_row_fills_citescore():
    row = _expanded_row()
    row["s2"] = {"venue": "Journal of High Energy Physics"}
    by_title = {}  # no SCImago table: proves CiteScore is independent
    annotated = annotate.annotate_row(
        row, _match({"citationCount": 7}), by_title, _cs_by_title()
    )
    # SCImago fields are null (no table) but the CiteScore join landed
    assert annotated.journal is None
    assert annotated.journal_citescore == 12.4
    assert annotated.journal_citescore_percentile == 99.0
    assert annotated.journal_citescore_rank == 3
    assert annotated.journal_citescore_rank_total == 214
    assert annotated.journal_citescore_category == "Nuclear Physics and Energy"


def test_annotate_row_citescore_independent_of_scimago():
    # the same venue is in the CiteScore table but NOT in the SCImago one;
    # both must be read off the one shared venue string, independently.
    njp = {
        "title": "New Journal of Physics",
        "citescore": 8.1,
        "percentile": 97.0,
        "rank": 5,
        "rank_total": 198,
        "subject": "Physics and Astronomy",
    }
    cs = {journal.normalize_venue(njp["title"]): njp}
    # build a SCImago table that deliberately does NOT contain this venue
    by_title = {
        journal.normalize_venue("Somewhere Else"): {"title": "Somewhere Else"}
    }
    row = _expanded_row()
    row["journal-ref"] = "New Journal of Physics"  # the venue-join key
    row["s2"] = {"venue": None}  # S2 had no venue; join falls back to ref
    annotated = annotate.annotate_row(row, (None, None), by_title, cs)
    assert annotated.journal_sjr is None  # not in SCImago
    assert annotated.journal_citescore == 8.1  # but in CiteScore


def test_annotate_row_citescore_unset_is_null():
    # no CiteScore table passed at all -> the fields stay null (backward
    # compatible with runs that have no --citescore)
    row = _expanded_row()
    row["s2"] = {"venue": "Journal of High Energy Physics"}
    annotated = annotate.annotate_row(row, (None, None), {})
    assert annotated.journal_citescore is None
    assert annotated.journal_citescore_category is None


def test_citescore_fields_no_venue():
    f = journal.citescore_fields(
        {"s2": {"venue": ""}, "journal-ref": ""}, _cs_by_title()
    )
    assert f["_matched"] is False
    assert f["journal_citescore"] is None


def test_run_citescore_count_in_manifest(tmp_path):
    cs = _citescore_table(tmp_path)
    src = tmp_path / "versions.jsonl"
    r1 = _expanded_row()  # its default doi/journal-ref; venue via s2 below
    r1["s2"] = {"venue": "Journal of High Energy Physics"}
    r2 = _expanded_row(
        id="1505.04951",
        chain_id="1505.04951",
        version="v1",
    )
    r2["s2"] = {"venue": "Some Unknown Venue"}  # not in either table
    src.write_text(json.dumps(r1) + "\n" + json.dumps(r2) + "\n")
    out = tmp_path / "papers-annotated.jsonl"
    rc = annotate.run(
        papers=src,
        out=out,
        citescore=cs,
        journals=None,  # no SCImago table: isolates the CiteScore column
        use_s2=False,
        log=lambda *a: None,
    )
    assert rc == 0
    written = [
        json.loads(l) for l in out.read_text().splitlines() if l.strip()
    ]
    assert written[0]["journal_citescore"] == 12.4
    assert written[1]["journal_citescore"] is None
    manifest = json.loads(
        (tmp_path / "papers-annotated.manifest.json").read_text()
    )
    assert manifest["with_citescore"] == 1


def test_run_citescore_missing_file(tmp_path):
    src = tmp_path / "versions.jsonl"
    src.write_text(json.dumps(_expanded_row()) + "\n")
    assert (
        annotate.run(
            papers=src,
            out=tmp_path / "o",
            citescore=tmp_path / "nope",
            use_s2=False,
            log=lambda *a: None,
        )
        == 1
    )


def test_run_offline_no_s2(tmp_path):
    src = tmp_path / "versions.jsonl"
    rows = [
        _expanded_row(),
        _expanded_row(
            id="1505.04951",
            chain_id="1505.04951",
            version="v2",
            chain_position=2,
        ),
        {"id": "no-version-row"},  # dropped
    ]
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "papers-annotated.jsonl"
    rc = annotate.run(papers=src, out=out, use_s2=False, log=lambda *a: None)
    assert rc == 0
    written = [
        json.loads(l) for l in out.read_text().splitlines() if l.strip()
    ]
    assert len(written) == 2
    # first row is the key: paper_id (the join key for eval)
    assert list(written[0])[0] == "paper_id"
    manifest = json.loads(
        (tmp_path / "papers-annotated.manifest.json").read_text()
    )
    assert manifest["papers"] == 2
    assert manifest["matched_s2"] == 0  # no-s2 offline run


def test_run_fields_order_and_venue_join(tmp_path):
    journals = _journals_table(tmp_path)
    src = tmp_path / "versions.jsonl"
    # two chains: one with a matchable venue, one without
    r1 = _expanded_row()
    r1["journal-ref"] = "New Journal of Physics"
    r2 = _expanded_row(id="1505.04951", chain_id="1505.04951", version="v1")
    r2["journal-ref"] = ""
    src.write_text(json.dumps(r1) + "\n" + json.dumps(r2) + "\n")
    out = tmp_path / "papers-annotated.jsonl"
    rc = annotate.run(
        papers=src,
        out=out,
        journals=journals,
        use_s2=False,
        log=lambda *a: None,
    )
    assert rc == 0
    written = [
        json.loads(l) for l in out.read_text().splitlines() if l.strip()
    ]
    # r1's venue (New Journal of Physics) matches the table
    assert written[0]["journal"] == "New Journal of Physics"
    assert written[0]["journal_sjr"] == 0.785
    assert written[0]["journal_sjr_quartile"] == 1
    # the headline category is the first-listed (best quartile) category
    assert written[0]["journal_category"] == "Physics and Astronomy (Q1)"
    # r2 has no venue
    assert written[1]["journal"] is None
    manifest = json.loads(
        (tmp_path / "papers-annotated.manifest.json").read_text()
    )
    assert manifest["with_venue"] == 1


def test_run_missing_input(tmp_path):
    assert (
        annotate.run(
            papers=tmp_path / "nope",
            out=tmp_path / "o",
            use_s2=False,
            log=lambda *a: None,
        )
        == 1
    )
