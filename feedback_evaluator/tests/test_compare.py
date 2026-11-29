import json

import pytest

from feedback_evaluator import compare


def _rec(
    id,
    paper,
    vec,
    doi=None,
    prompt_id=None,
    impact=None,
    citations=None,
    originality=None,
    overall=None,
    journal=None,
    journal_sjr=None,
    journal_sjr_quartile=None,
    journal_category=None,
):
    return {
        "id": id,
        "paper": paper,
        "doi": doi,
        "vector": vec,
        "prompt_id": prompt_id,
        "impact_score": impact,
        "originality_score": originality,
        "overall_paper_score": overall,
        "citations": citations,
        "journal": journal,
        "journal_sjr": journal_sjr,
        "journal_sjr_quartile": journal_sjr_quartile,
        "journal_category": journal_category,
    }


def test_build_report_all_pairs():
    records = [
        _rec("p1#P1", "p1", [1.0, 0.0, 0.0], "10.1/p1", "P1", 4.0, 100),
        _rec("p1#P2", "p1", [1.0, 0.0, 0.1], "10.1/p1", "P2", 3.5, 100),
        _rec("p2#P1", "p2", [0.0, 1.0, 0.0], None, "P1", 2.0, 40),
    ]
    report = compare.build_report(records)
    assert report["n_pairs"] == 3
    assert report["scope"] == "all-pairs"
    # report-level noise-free: no source / n_lines / near-dups
    for key in ("source", "n_lines", "near_duplicate_pairs"):
        assert key not in report
    # most similar pair is the two p1 units (cos ~ 1/1.005)
    top = report["unit_pairs"][0]
    assert {top["a"], top["b"]} == {"p1#P1", "p1#P2"}
    assert abs(top["cosine"] - 1 / (1 + 0.1**2) ** 0.5) < 1e-6
    assert top["same_paper"] is True
    # a same-paper pair IS a control row: it carries the impact metrics
    # (both units have impact scores; the paper's own citations double)
    assert top["total_human_impact"] == 200
    assert top["total_llm_impact"] == 7.5
    assert top["x_llm_impact"] == 0.5
    assert top["same_prompt"] is False
    assert {top["prompt_a"], top["prompt_b"]} == {"P1", "P2"}
    assert top["doi_a"] == "10.1/p1" and top["doi_b"] == "10.1/p1"
    assert report["papers_dois"] == {"p1": "10.1/p1", "p2": None}
    # per-paper rows (a list, one row per paper) + the per-paper impact view
    pp = {r["paper"]: r for r in report["papers"]["values"]}
    p1, p2 = pp["p1"], pp["p2"]
    assert p1["units"] == 2 and p1["intra_paper_mean"] > 0.99
    assert p1["avg_llm_impact"] == 3.75  # mean(4.0, 3.5) over the prompts
    assert p1["citations"] == 100
    # _rec sets no journal fields -> a None journal key on the paper row
    assert p2 == {
        "paper": "p2",
        "chain": "p2",
        "units": 1,
        "avg_llm_impact": 2.0,
        "citations": 40,
        "journal": None,
    }
    # unit-level view for the per-prompt chart
    units = {u["id"]: u for u in report["units"]["values"]}
    assert units["p1#P1"] == {
        "id": "p1#P1",
        "paper": "p1",
        "chain": "p1",
        "prompt_id": "P1",
        "llm_impact": 4.0,
        "llm_originality": None,  # _rec sets no originality/overall
        "llm_overall": None,
        "journal": None,
        "journal_sjr": None,
        "journal_sjr_quartile": None,
        "journal_category": None,
    }
    assert units["p2#P1"]["llm_impact"] == 2.0
    # normalization is L2: stats stay within [-1, 1]
    assert (
        -1.0
        <= report["cosine_stats"]["values"]["min"]
        <= report["cosine_stats"]["values"]["max"]
        <= 1.0
    )


def test_units_carry_all_llm_scores():
    # a record with the full score trio shows all three in units. Versioned
    # ids so the chain (v-suffix stripped) is exercised, not incidental.
    recs = [
        _rec(
            "p1v1#P1",
            "p1v1",
            [1.0],
            "10.1",
            "P1",
            4.0,
            100,
            originality=5,
            overall=3,
        ),
        _rec(
            "p1v2#P2",
            "p1v2",
            [0.0],
            "10.1",
            "P2",
            2.0,
            100,
            originality=1,
            overall=2,
        ),
    ]
    units = {u["id"]: u for u in compare.build_report(recs)["units"]["values"]}
    # both versions of p1 carry the same (v-stripped) chain
    assert units["p1v1#P1"]["chain"] == "p1"
    assert units["p1v2#P2"]["chain"] == "p1"
    assert units["p1v1#P1"]["llm_impact"] == 4.0
    assert units["p1v1#P1"]["llm_originality"] == 5
    assert units["p1v1#P1"]["llm_overall"] == 3
    assert units["p1v2#P2"]["llm_impact"] == 2.0
    assert units["p1v2#P2"]["llm_originality"] == 1
    assert units["p1v2#P2"]["llm_overall"] == 2


def test_journals_section_aggregates_venues():
    # two papers both in "Phys Rev" (with SJR 2.79/Q1), one arXiv-only
    # (journal null) which must NOT form a journals row.
    recs = [
        _rec(
            "p1#P1",
            "p1",
            [1.0, 0.0],
            "10.1/p1",
            "P1",
            4.0,
            100,
            journal="Physical Review Letters",
            journal_sjr=2.79,
            journal_sjr_quartile=1,
            journal_category="Physics, nuclear",
        ),
        _rec(
            "p1#P2",
            "p1",
            [1.0, 0.0],
            "10.1/p1",
            "P2",
            3.0,
            100,
            journal="Physical Review Letters",
            journal_sjr=2.79,
            journal_sjr_quartile=1,
            journal_category="Physics, nuclear",
        ),
        _rec(
            "p2#P1",
            "p2",
            [0.0, 1.0],
            "10.2/p2",
            "P1",
            2.0,
            40,
            journal="Advances in Mathematics",
            journal_sjr=2.27,
            journal_sjr_quartile=1,
            journal_category="Mathematics, applied",
        ),
        _rec(
            "p2#P2",
            "p2",
            [0.0, 1.0],
            "10.2/p2",
            "P2",
            2.0,
            40,
            journal="Advances in Mathematics",
            journal_sjr=2.27,
            journal_sjr_quartile=1,
            journal_category="Mathematics, applied",
        ),
        _rec(
            "p3#P1",
            "p3",
            [0.0, 0.0],
            None,
            "P1",
            1.0,
            None,
            journal=None,
            journal_sjr=None,
            journal_sjr_quartile=None,
            journal_category=None,
        ),
    ]
    report = compare.build_report(recs)
    jr = {r["journal"]: r for r in report["journals"]["values"]}
    # the null-journal paper forms no row
    assert len(jr) == 2 and "p3" not in jr
    # one physical-review row: both its prompts -> 2 units, 1 paper
    prl = jr["Physical Review Letters"]
    assert prl["journal_sjr"] == 2.79 and prl["journal_sjr_quartile"] == 1
    assert prl["journal_category"] == "Physics, nuclear"
    assert prl["papers"] == 1 and prl["units"] == 2
    # sorted by descending sjr: PRL (2.79) before Adv. Math (2.27)
    assert [r["journal"] for r in report["journals"]["values"]] == [
        "Physical Review Letters",
        "Advances in Mathematics",
    ]


def test_cosine_split_within_vs_between_paper():
    # p1 has two near-identical units; p2 is orthogonal to both. So the one
    # same-paper pair (p1) is high-cosine and the two cross-paper pairs are
    # cosine 0: the within/between split is well defined.
    records = [
        _rec("p1#P1", "p1", [1.0, 0.0, 0.0], "10.1/p1", "P1", 4.0, 100),
        _rec("p1#P2", "p1", [1.0, 0.0, 0.1], "10.1/p1", "P2", 3.5, 100),
        _rec("p2#P1", "p2", [0.0, 1.0, 0.0], None, "P1", 2.0, 40),
    ]
    report = compare.build_report(records)
    split = report["cosine_split"]["values"]
    w = split["within_paper"]
    assert w["max"] > 0.99  # the two p1 units, near-identical
    b = split["between_paper"]
    assert b["max"] == 0.0 and b["min"] == 0.0  # p1 vs p2 are orthogonal
    # within mean / between mean is undefined as a mean ratio when between is
    # all zeros, so it is omitted
    assert "mean_within_vs_between" not in split


def test_cosine_split_ratio_when_between_nonzero():
    # p1 near-identical within; p2 offset but nonzero overlap with p1, so the
    # between mean > 0 and the ratio is present.
    records = [
        _rec("p1#P1", "p1", [1.0, 0.0, 0.0]),
        _rec("p1#P2", "p1", [1.0, 0.0, 0.1]),
        _rec("p2#P1", "p2", [0.7, 0.7, 0.0]),
    ]
    report = compare.build_report(records)
    split = report["cosine_split"]["values"]
    assert split["mean_within_vs_between"] > 1.0


def test_cosine_split_within_papers_only_has_no_between():
    records = [
        _rec("p1#P1", "p1", [1.0, 0.0, 0.0]),
        _rec("p1#P2", "p1", [1.0, 0.0, 0.1]),
        _rec("p2#P1", "p2", [0.0, 1.0, 0.0]),
    ]
    report = compare.build_report(records, within_papers=True)
    split = report["cosine_split"]["values"]
    assert "within_paper" in split
    assert "between_paper" not in split
    assert "mean_within_vs_between" not in split


def test_pair_impact_metrics():
    # cross-paper units with impact scores: llm/x always computed
    a = {"paper": "p1", "prompt_id": "P1", "impact_score": 4.0}
    b = {"paper": "p2", "prompt_id": "P1", "impact_score": 2.0}
    citations = {"p1": 100, "p2": 40}
    assert compare.pair_impact(a, b, citations) == {
        "total_human_impact": 140,
        "x_human_impact": 60,
        "total_llm_impact": 6.0,
        "x_llm_impact": 2.0,
        "same_prompt": True,
    }

    # different prompts: same numbers, same_prompt is False
    b2 = {"paper": "p2", "prompt_id": "P2", "impact_score": 2.0}
    assert compare.pair_impact(a, b2, citations) == {
        "total_human_impact": 140,
        "x_human_impact": 60,
        "total_llm_impact": 6.0,
        "x_llm_impact": 2.0,
        "same_prompt": False,
    }

    # missing citations on one side: the other counts, x_human is None
    assert compare.pair_impact(a, b, {"p1": 100}) == {
        "total_human_impact": 100,
        "x_human_impact": None,
        "total_llm_impact": 6.0,
        "x_llm_impact": 2.0,
        "same_prompt": True,
    }

    # a missing impact_score leaves llm/x as None (not a fake 0)
    no_imp = {"paper": "p1", "prompt_id": "P1"}
    assert (
        compare.pair_impact(no_imp, b, citations)["total_llm_impact"] is None
    )
    assert compare.pair_impact(no_imp, b, citations)["x_llm_impact"] is None

    # neither paper has citations nor prompts: all None / same_prompt False
    assert compare.pair_impact({"paper": "p1"}, {"paper": "p2"}, {}) == {
        "total_human_impact": None,
        "x_human_impact": None,
        "total_llm_impact": None,
        "x_llm_impact": None,
        "same_prompt": False,
    }


def test_report_rows_carry_prompt_and_impact():
    # the cross-paper same-prompt treatment row
    records = [
        _rec("p1#P1", "p1", [1.0, 0.0], "10.1/p1", "P1", 4.0, 100),
        _rec("p2#P1", "p2", [0.0, 1.0], None, "P1", 2.0, 40),
    ]
    report = compare.build_report(records)
    row = report["unit_pairs"][0]
    assert row["same_paper"] is False
    assert row["same_prompt"] is True
    assert row["prompt_a"] == row["prompt_b"] == "P1"
    assert row["total_human_impact"] == 140
    assert row["total_llm_impact"] == 6.0
    assert row["x_llm_impact"] == 2.0


def test_avg_impact_by_paper():
    # _rec(id, paper, vec, doi, prompt_id, impact, citations)
    records = [
        _rec("p1#P1", "p1", [1.0], "10.1", "P1", 4.0, 1),
        _rec("p1#P2", "p1", [1.0], "10.1", "P2", 6.0, 1),
        _rec("p2#P1", "p2", [1.0], None, "P1", 2.0, 1),
        # a unit with no score is ignored, not a 0
        _rec("p2#P2", "p2", [1.0], None, "P2", None, 1),
    ]
    got = compare.avg_impact_by_paper(records)
    assert got["p1"] == 5.0  # mean(4, 6)
    assert got["p2"] == 2.0  # only the scored unit counts


def test_paper_pairs_average_over_prompts():
    # p1's two prompts (impact 4, 6) average to 5.0; p2's (2, 3) to 2.5.
    # The vector pairs are orthogonal, so mean cross cos is 0.
    records = [
        _rec("p1#P1", "p1", [1.0, 0.0], "10.1/p1", "P1", 4.0, 100),
        _rec("p1#P2", "p1", [1.0, 0.0], "10.1/p1", "P2", 6.0, 100),
        _rec("p2#P1", "p2", [0.0, 1.0], None, "P1", 2.0, 40),
        _rec("p2#P2", "p2", [0.0, 1.0], None, "P2", 3.0, 40),
    ]
    report = compare.build_report(records)
    # one paper-pair row (p1, p2), sorted desc by mean_cosine
    row = report["paper_pairs"]["values"][0]
    assert len(report["paper_pairs"]["values"]) == 1
    assert row["paper_a"] == "p1" and row["paper_b"] == "p2"
    assert row["avg_llm_impact_a"] == 5.0
    assert row["avg_llm_impact_b"] == 2.5
    assert row["avg_x_llm_impact"] == 2.5
    # human side: citations are paper-level constants (no averaging),
    # x is the abs difference
    assert row["human_impact_a"] == 100  # p1's citation count
    assert row["human_impact_b"] == 40  # p2's citation count
    assert row["x_human_impact"] == 60
    assert row["mean_cosine"] == 0.0
    assert row["total_human_impact"] == 140
    assert row["doi_a"] == "10.1/p1" and row["doi_b"] is None
    # raw unit rows still present, untouched
    assert report["n_pairs"] == 6


def test_per_paper_uses_unscored_units_no_fake_impact():
    # an unscored unit counts towards `units` but not the impact average
    records = [
        _rec("p1#P1", "p1", [1.0], "10.1", "P1", 4.0, 100),
        _rec("p1#P2", "p1", [1.0], "10.1", "P2", None, 100),
    ]
    report = compare.build_report(records)
    stats = {r["paper"]: r for r in report["papers"]["values"]}["p1"]
    assert stats["units"] == 2
    assert stats["avg_llm_impact"] == 4.0  # only the scored prompt counts
    assert stats["citations"] == 100
    assert stats["intra_paper_mean"] == 1.0  # identical vectors


def test_build_report_within_papers_only():
    records = [
        _rec("p1#P1", "p1", [1.0, 0.0, 0.0]),
        _rec("p1#P2", "p1", [1.0, 0.0, 0.1]),
        _rec("p2#P1", "p2", [0.0, 1.0, 0.0]),
    ]
    report = compare.build_report(records, within_papers=True)
    assert report["scope"] == "within-papers"
    assert report["n_pairs"] == 1  # only the p1 pair
    # even within-papers, the single row keeps its control fields
    assert report["unit_pairs"][0]["same_paper"] is True
    assert report["unit_pairs"][0]["same_prompt"] is False


def test_chain_id_of():
    assert compare.chain_id_of("1505.04951v2") == "1505.04951"
    assert compare.chain_id_of("2104.09209v14") == "2104.09209"
    # no version suffix: a chain of one
    assert compare.chain_id_of("1410.6612") == "1410.6612"


def test_pairs_carry_chain_fields():
    # v1 vs v2 of the same base id: same_chain, chain labelled
    a = _rec("p1v1#P1", "p1v1", [1.0, 0.0], None, "P1", 4.0, 100)
    b = _rec("p1v2#P1", "p1v2", [0.9, 0.1], None, "P1", 3.0, 100)
    c = _rec("p2v1#P1", "p2v1", [0.0, 1.0], None, "P1", 2.0, 40)
    report = compare.build_report([a, b, c])
    # top-level chain list: the base ids the papers belong to
    assert report["chain_ids"] == ["p1", "p2"]
    rows = {(r["paper_a"], r["paper_b"]): r for r in report["unit_pairs"]}
    same = rows[("p1v1", "p1v2")]
    assert same["same_chain"] is True
    assert same["chain"] == "p1"
    cross_v = rows[("p1v1", "p2v1")]
    assert cross_v["same_chain"] is False
    assert cross_v["chain"] is None
    # an id with no version suffix is a singleton chain: only same-paper
    # pairs can share it, and paper_pairs (distinct papers) never will
    d = _rec("solo#P1", "solo", [1.0, 1.0], None, "P1", 1.0, 5)
    r2 = {
        (r["paper_a"], r["paper_b"]): r
        for r in compare.build_report([a, d])["unit_pairs"]
    }
    assert r2[("p1v1", "solo")]["same_chain"] is False
    assert r2[("p1v1", "solo")]["chain"] is None


def test_paper_pairs_carry_chain_fields():
    records = [
        _rec("p1v1#P1", "p1v1", [1.0, 0.0], "10.1/p1", "P1", 4.0, 100),
        _rec("p1v2#P1", "p1v2", [0.9, 0.1], "10.1/p1", "P1", 3.0, 100),
        _rec("p2v1#P1", "p2v1", [0.0, 1.0], None, "P1", 2.0, 40),
    ]
    report = compare.build_report(records)
    rows = {
        (r["paper_a"], r["paper_b"]): r
        for r in report["paper_pairs"]["values"]
    }
    within = rows[("p1v1", "p1v2")]
    assert within["same_chain"] is True
    assert within["chain"] == "p1"
    # the cross-chain pairs carry null chains
    for row in rows[("p1v1", "p2v1")], rows[("p1v2", "p2v1")]:
        assert row["same_chain"] is False
        assert row["chain"] is None


def test_build_report_errors():
    with pytest.raises(ValueError, match="at least 2"):
        compare.build_report([_rec("a", "p", [1.0])])


def test_run_writes_report(tmp_path):
    records = [
        _rec("p1#P1", "p1", [1.0, 0.0, 0.0]),
        _rec("p1#P2", "p1", [1.0, 0.0, 0.1]),
        _rec("p2#P1", "p2", [0.0, 1.0, 0.0]),
    ]
    f = tmp_path / "embeddings.jsonl"
    with f.open("w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    rc = compare.run(embeddings_file=f, out_dir=tmp_path / "results")
    assert rc == 0
    report = json.load(open(tmp_path / "results" / "overlap_report.json"))
    assert report["n_pairs"] == 3
    assert report["unit_pairs"][0]["a"] in {"p1#P1", "p1#P2"}
    assert "created_at" in report
    assert "source" not in report and "n_lines" not in report


def test_run_missing_file(tmp_path):
    assert (
        compare.run(
            embeddings_file=tmp_path / "nope.jsonl", out_dir=tmp_path / "r"
        )
        == 1
    )
