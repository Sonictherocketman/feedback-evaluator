import contextlib
import io

import pytest

from feedback_evaluator import evaluator
from feedback_evaluator.evaluator import EvaluationRecord, Prompt


def make_record(**overrides) -> EvaluationRecord:
    base = dict(
        paper_id="p",
        doi="10.1000/example.2024.1",
        prompt_id="a",
        feedback_id="p-a",
        feedback="some critique text",
        originality_score=3,
        overall_paper_score=4,
        impact_score=5,
        prompt_title="A",
        model="sonnet",
        created_at="t",
    )
    base.update(overrides)
    return EvaluationRecord(**base)


# ---------------------------------------------------------------- extract


def test_extract_scores_ok():
    text = (
        "Some prose about the paper.\n\n```json\n"
        '{"originality_score": 4, "overall_paper_score": "2.5", '
        '"impact_score": 3}\n```\n'
    )
    scores, body = evaluator.extract_scores(text)
    assert scores == {
        "originality_score": 4,
        "overall_paper_score": 2.5,
        "impact_score": 3,
    }
    assert "```json" not in body
    assert body.startswith("Some prose")


def test_extract_scores_missing_block():
    scores, body = evaluator.extract_scores("just prose, no block")
    assert scores is None
    assert body == "just prose, no block"


def test_extract_scores_skips_invalid_json_blocks():
    text = (
        "noise\n```json\n{not json}\n```\nmore\n```json\n"
        '{"originality_score": 1}\n```\n'
    )
    scores, body = evaluator.extract_scores(text)
    # the valid block wins; a missing key is present as None, not absent
    assert scores == {
        "originality_score": 1,
        "overall_paper_score": None,
        "impact_score": None,
    }
    # prose around the valid block remains
    assert body.strip() == "noise\n```json\n{not json}\n```\nmore"


def test_extract_scores_last_block_wins():
    text = (
        '```json\n{"originality_score": 1}\n```\n'
        'mid text\n```json\n{"overall_paper_score": 2}\n```\n'
    )
    scores, _ = evaluator.extract_scores(text)
    assert scores["originality_score"] is None
    assert scores["overall_paper_score"] == 2


# ------------------------------------------------------------------ codec


def test_coerce_score():
    assert evaluator.coerce_score(3) == 3
    assert evaluator.coerce_score(2.5) == 2.5
    assert evaluator.coerce_score("4") == 4.0
    assert evaluator.coerce_score(True) is None
    assert evaluator.coerce_score("n/a") is None
    assert evaluator.coerce_score(None) is None


# --------------------------------------------------------------- validate


def test_validate_feedback_clean():
    assert evaluator.validate_feedback(make_record()) == []


def test_validate_feedback_issues():
    record = make_record(
        feedback="   ",
        originality_score=None,
        overall_paper_score=-1,
        impact_score="oops",
    )
    kinds = {issue["kind"] for issue in evaluator.validate_feedback(record)}
    assert kinds == {"empty", "missing-score", "score-range", "bad-score"}


def test_validate_feedback_range_covers_all_three_scores():
    # all three scores share the 0-5 rubric, so all three must be range-checked
    issues = evaluator.validate_feedback(make_record(impact_score=9))
    assert [i["kind"] for i in issues] == ["score-range"]
    assert issues[0]["detail"] == "impact_score=9 outside 0-5"
    # a clean 0-5 record stays issue-free
    assert evaluator.validate_feedback(make_record(impact_score=0)) == []


# ---------------------------------------------------------------- catalog


def test_load_catalog_yaml(tmp_path):
    path = tmp_path / "catalog.yaml"
    path.write_text(
        "- id: a\n  title: A\n  prompt: Do A.\n" "- Bare prompt line\n"
    )
    prompts = evaluator.load_catalog(path)
    assert prompts == [
        Prompt("a", "A", "Do A."),
        # bare string gets a position-based auto id (2nd entry -> P02)
        Prompt("P02", "Bare prompt line", "Bare prompt line"),
    ]


def test_load_catalog_single_mapping(tmp_path):
    path = tmp_path / "one.yaml"
    path.write_text("id: a\nprompt: Do A.\n")
    assert evaluator.load_catalog(path) == [Prompt("a", "Do A.", "Do A.")]


def test_load_catalog_errors(tmp_path):
    missing = tmp_path / "missing.yaml"
    missing.write_text("- {id: x, title: no prompt field here}\n")
    with pytest.raises(ValueError, match="'prompt'"):
        evaluator.load_catalog(missing)

    dup = tmp_path / "dup.yaml"
    dup.write_text("- {id: x, prompt: one}\n- {id: x, prompt: two}\n")
    with pytest.raises(ValueError, match="duplicate"):
        evaluator.load_catalog(dup)

    not_list = tmp_path / "scalar.yaml"
    not_list.write_text("just a bare string, not a list\n")
    with pytest.raises(ValueError, match="YAML list"):
        evaluator.load_catalog(not_list)

    with pytest.raises(FileNotFoundError):
        evaluator.load_catalog(tmp_path / "absent.yaml")


# ------------------------------------------------------------------- misc


def test_discover_papers(tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"%PDF")
    (tmp_path / "notes.txt").write_text("x")
    (tmp_path / "sub").mkdir()
    papers = evaluator.discover_papers(tmp_path)
    assert [p.name for p in papers] == ["a.pdf"]
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        evaluator.discover_papers(empty)
    with pytest.raises(FileNotFoundError):
        evaluator.discover_papers(tmp_path / "missing")


def test_load_system_prompt(tmp_path):
    path = tmp_path / "system.md"
    path.write_text("  be a harsh reviewer \n")
    assert evaluator.load_system_prompt(path) == "be a harsh reviewer"
    empty = tmp_path / "empty.md"
    empty.write_text("   \n")
    with pytest.raises(ValueError):
        evaluator.load_system_prompt(empty)
    with pytest.raises(FileNotFoundError):
        evaluator.load_system_prompt(tmp_path / "absent.md")


def test_score_line():
    line = evaluator.score_line(make_record())
    assert line == (
        "> scores: originality_score=3, overall_paper_score=4, "
        "impact_score=5"
    )
    no_impact = make_record(impact_score=None)
    assert "impact_score=n/a" in evaluator.score_line(no_impact)


def test_render_feedback_file_no_doi():
    markdown = evaluator.render_feedback_file(
        "p", [Prompt("a", "A", "q")], [], set(), "sonnet", doi=None
    )
    assert "- DOI:" not in markdown
    assert "- Model: sonnet" in markdown


def test_render_feedback_file_shows_doi():
    markdown = evaluator.render_feedback_file(
        "p",
        [Prompt("a", "A", "q")],
        [],
        set(),
        "sonnet",
        doi="10.1038/s41586-023-06137-x",
    )
    assert "- DOI: 10.1038/s41586-023-06137-x" in markdown
    assert markdown.index("- DOI:") < markdown.index("- Model:")


def test_render_feedback_file():
    prompts = [
        Prompt("a", "Section A", "q a"),
        Prompt("b", "Section B", "q b"),
    ]
    records = [make_record(feedback_id="p-b", prompt_id="b")]
    markdown = evaluator.render_feedback_file(
        "p", prompts, records, {("p", "a")}, "sonnet"
    )
    assert markdown.startswith("# Feedback: p")
    assert "## [p-a] Section A" in markdown
    assert "## [p-b] Section B" in markdown
    assert evaluator.score_line(records[0]) in markdown
    assert "_Evaluation failed (re-run to retry.)_" in markdown


def test_render_feedback_file_shows_warnings():
    records = [make_record(warnings=["agent failed: subtype=x"])]
    markdown = evaluator.render_feedback_file(
        "p", [Prompt("a", "A", "q")], records, set(), "sonnet"
    )
    assert "> warning: agent failed: subtype=x" in markdown


def test_cli_eval_forwards_data_catalog_to_run(tmp_path, monkeypatch):
    """Regression: every CLI --flag for eval must reach evaluator.run as
    its named kwarg. A mismatch (e.g. data_catalog vs catalog_data) used
    to land silently in run()'s **_ grab-bag, dropping the catalogue so
    every record got doi=null / citations=null."""
    import json

    from feedback_evaluator import cli

    # a fake pdf is fine: extract_doi is monkeypatched below, so the
    # non-null doi can only come from --annotated
    papers = tmp_path / "pdfs"
    papers.mkdir()
    (papers / "1410.6612v1.pdf").write_bytes(b"%PDF-1.4 fake")

    system = tmp_path / "system.md"
    system.write_text("You critique papers.\n")
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text("- prompt: rate the paper\n")

    data_catalog = tmp_path / "data.jsonl"
    data_catalog.write_text(
        json.dumps(
            {
                "paper_id": "1410.6612v1",
                "doi": "10.48550/arXiv.1410.6612",
                "citation_count": 7,
            }
        )
        + "\n"
    )

    # stub out the agent (no SDK session) and the PDF-DOI fallback (so a
    # non-null doi proves the value came from --annotated, not the PDF)
    monkeypatch.setattr(
        evaluator,
        "evaluate_one",
        lambda prompt, read_ref, options: (
            "Fine work overall.\n\n```json\n"
            '{"originality_score": 3, "overall_paper_score": 4, '
            '"impact_score": 5}\n```',
            [],
        ),
    )
    monkeypatch.setattr(evaluator, "extract_doi", lambda path: "WRONG-DOI")

    rc = cli.main(
        [
            "eval",
            "--papers-dir",
            str(papers),
            "--system",
            str(system),
            "--catalog",
            str(catalog),
            "--feedback-dir",
            str(tmp_path / "feedback"),
            "--annotated",
            str(data_catalog),
        ]
    )
    assert rc == 0
    rows = [
        json.loads(line)
        for line in (tmp_path / "feedback" / "evaluations.jsonl")
        .read_text()
        .splitlines()
        if line.strip()
    ]
    assert len(rows) == 1
    assert rows[0]["doi"] == "10.48550/arXiv.1410.6612"
    assert rows[0]["citations"] == 7


def test_eval_data_catalog_path_typo_logs_zero_rows(tmp_path, monkeypatch):
    """Regression: a wrong --annotated path used to fail silently --
    every record got doi/citations null and it took forensic checks to
    find out. Now the run logs the number of catalogue rows it loaded
    and names the papers with no match, so a 0-row start is visible
    immediately instead of hiding behind N null rows.
    """
    import json
    from pathlib import Path

    from feedback_evaluator import cli

    papers = tmp_path / "pdfs"
    papers.mkdir()
    (papers / "paper1.pdf").write_bytes(b"%PDF-1.4 fake")

    system = tmp_path / "system.md"
    system.write_text("You critique papers.\n")
    prompt_catalog = tmp_path / "catalog.yaml"
    prompt_catalog.write_text("- prompt: rate the paper\n")

    monkeypatch.setattr(
        evaluator,
        "evaluate_one",
        lambda prompt, read_ref, options: (
            "OK.\n\n```json\n"
            '{"originality_score": 3, "overall_paper_score": 4, '
            '"impact_score": 5}\n```',
            [],
        ),
    )
    monkeypatch.setattr(
        evaluator, "discover_papers", lambda d: [Path(d) / "paper1.pdf"]
    )
    monkeypatch.setattr(evaluator, "extract_doi", lambda p: None)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli.main(
            [
                "eval",
                "--papers-dir",
                str(papers),
                "--system",
                str(system),
                "--catalog",
                str(prompt_catalog),
                "--feedback-dir",
                str(tmp_path / "feedback"),
                # the typo'd path -- the file does not exist
                "--annotated",
                str(tmp_path / "no-such-file.jsonl"),
            ]
        )
    assert rc == 0
    log = buf.getvalue()
    assert "catalogue: 0 row(s)" in log
    assert "no catalogue row" in log and "paper1.pdf" in log
    rows = [
        json.loads(line)
        for line in (tmp_path / "feedback" / "evaluations.jsonl")
        .read_text()
        .splitlines()
        if line.strip()
    ]
    assert len(rows) == 1
    assert rows[0]["doi"] is None
    assert rows[0]["citations"] is None


def test_eval_catalogue_startup_log_reports_row_count(tmp_path, monkeypatch):
    """The happy-path counterpart to the typo test: a well-formed
    catalogue prints its row count at startup instead of being silent
    (an operator can't spot a missing file by comparing 'Evaluating 23
    x 14' against an expected number of papers).
    """
    import json
    from pathlib import Path

    from feedback_evaluator import cli

    papers = tmp_path / "pdfs"
    papers.mkdir()
    (papers / "paper1.pdf").write_bytes(b"%PDF-1.4 fake")

    system = tmp_path / "system.md"
    system.write_text("You critique papers.\n")
    prompt_catalog = tmp_path / "catalog.yaml"
    prompt_catalog.write_text("- prompt: rate the paper\n")
    data_catalog = tmp_path / "data.jsonl"
    data_catalog.write_text(
        json.dumps(
            {
                "paper_id": "paper1",
                "doi": "10.1/should-appear",
                "citation_count": 5,
            }
        )
        + "\n"
    )

    monkeypatch.setattr(
        evaluator,
        "evaluate_one",
        lambda prompt, read_ref, options: (
            "OK.\n\n```json\n"
            '{"originality_score": 3, "overall_paper_score": 4, '
            '"impact_score": 5}\n```',
            [],
        ),
    )
    monkeypatch.setattr(
        evaluator, "discover_papers", lambda d: [Path(d) / "paper1.pdf"]
    )
    monkeypatch.setattr(evaluator, "extract_doi", lambda p: None)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli.main(
            [
                "eval",
                "--papers-dir",
                str(papers),
                "--system",
                str(system),
                "--catalog",
                str(prompt_catalog),
                "--feedback-dir",
                str(tmp_path / "feedback"),
                "--annotated",
                str(data_catalog),
            ]
        )
    assert rc == 0
    assert "catalogue: 1 row(s)" in buf.getvalue()
    assert "no catalogue row" not in buf.getvalue()
    rows = [
        json.loads(line)
        for line in (tmp_path / "feedback" / "evaluations.jsonl")
        .read_text()
        .splitlines()
        if line.strip()
    ]
    assert rows[0]["doi"] == "10.1/should-appear"
    assert rows[0]["citations"] == 5


def test_eval_passes_text_file_when_extract_produced_one(
    tmp_path, monkeypatch
):
    """Regression: the text-dir lookup built ``<text-dir>/<name>.txt``
    where name was the full ``1410.6612v1.pdf`` -> a ``.pdf.txt`` file
    that extract never writes, so eval silently fell back to the raw
    PDF on every run despite the README claiming it hand the model the
    extracted text. extract writes ``<text-dir>/<stem>.txt``; the
    lookup must match that."""
    from pathlib import Path

    from feedback_evaluator import cli

    papers = tmp_path / "pdfs"
    papers.mkdir()
    (papers / "paper1.pdf").write_bytes(b"%PDF-1.4 fake")

    # extract writes the stem (not the pdf filename) with a .txt suffix
    text_dir = tmp_path / "text"
    text_dir.mkdir()
    (text_dir / "paper1.txt").write_text("the paper's text\n")

    system = tmp_path / "system.md"
    system.write_text("You critique papers.\n")
    prompt_catalog = tmp_path / "catalog.yaml"
    prompt_catalog.write_text("- prompt: rate the paper\n")

    seen_read_refs: list[str] = []

    monkeypatch.setattr(
        evaluator,
        "evaluate_one",
        lambda prompt, read_ref, options: (
            seen_read_refs.append(read_ref),
            (
                "OK.\n\n```json\n"
                '{"originality_score": 3, "overall_paper_score": 4, '
                '"impact_score": 5}\n```',
                [],
            ),
        )[1],
    )
    monkeypatch.setattr(
        evaluator, "discover_papers", lambda d: [Path(d) / "paper1.pdf"]
    )
    monkeypatch.setattr(evaluator, "extract_doi", lambda p: None)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli.main(
            [
                "eval",
                "--papers-dir",
                str(papers),
                "--system",
                str(system),
                "--catalog",
                str(prompt_catalog),
                "--text-dir",
                str(text_dir),
                "--feedback-dir",
                str(tmp_path / "feedback"),
            ]
        )
    assert rc == 0
    # the agent got the extracted .txt, not the raw .pdf
    assert seen_read_refs == [str(text_dir / "paper1.txt")]
    assert seen_read_refs[0].endswith(".txt")
    assert "  (text)" in buf.getvalue()


def test_eval_falls_back_to_pdf_when_no_text_file(tmp_path, monkeypatch):
    """Counterpart: with --text-dir given but no matching .txt, the
    raw PDF is handed to the model and the (text) tag is absent."""
    from pathlib import Path

    from feedback_evaluator import cli

    papers = tmp_path / "pdfs"
    papers.mkdir()
    (papers / "paper1.pdf").write_bytes(b"%PDF-1.4 fake")

    text_dir = tmp_path / "text"
    text_dir.mkdir()  # exists, but empty (no paper1.txt)

    system = tmp_path / "system.md"
    system.write_text("You critique papers.\n")
    prompt_catalog = tmp_path / "catalog.yaml"
    prompt_catalog.write_text("- prompt: rate the paper\n")

    seen_read_refs: list[str] = []

    monkeypatch.setattr(
        evaluator,
        "evaluate_one",
        lambda prompt, read_ref, options: (
            seen_read_refs.append(read_ref),
            (
                "OK.\n\n```json\n"
                '{"originality_score": 3, "overall_paper_score": 4, '
                '"impact_score": 5}\n```',
                [],
            ),
        )[1],
    )
    monkeypatch.setattr(
        evaluator, "discover_papers", lambda d: [Path(d) / "paper1.pdf"]
    )
    monkeypatch.setattr(evaluator, "extract_doi", lambda p: None)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli.main(
            [
                "eval",
                "--papers-dir",
                str(papers),
                "--system",
                str(system),
                "--catalog",
                str(prompt_catalog),
                "--text-dir",
                str(text_dir),
                "--feedback-dir",
                str(tmp_path / "feedback"),
            ]
        )
    assert rc == 0
    # fell back to the PDF
    assert seen_read_refs == [str(papers / "paper1.pdf")]
    assert "  (text)" not in buf.getvalue()


def test_eval_refreshes_stale_records_with_new_catalog_fields(
    tmp_path, monkeypatch
):
    """Regression: a pair already in evaluations.jsonl is a resume skip, so a
    pair written before the catalogue gained fields (the SCImago journal
    columns, or by an older code version) would stay null forever -- the agent
    is never re-run for it. Refresh patches the catalogue values onto existing
    records whose fields are still null (one-way, idempotent) and rewrites the
    file, so embed/compare see the journal fields without a re-evaluation.

    This is why the journal section came back empty after a real pipeline run:
    evaluations.jsonl predated the journal fields and eval skipped every pair.
    """
    import json
    from pathlib import Path

    from feedback_evaluator import cli

    papers = tmp_path / "pdfs"
    papers.mkdir()
    (papers / "paper1.pdf").write_bytes(b"%PDF-1.4 fake")

    system = tmp_path / "system.md"
    system.write_text("You critique papers.\n")
    prompt_catalog = tmp_path / "catalog.yaml"
    prompt_catalog.write_text("- prompt: rate the paper\n")

    # the catalogue (with the new journal fields) is the join source. The
    # join key is the PDF filename basename.
    data_catalog = tmp_path / "data.jsonl"
    data_catalog.write_text(
        json.dumps(
            {
                "paper_id": "paper1",
                "doi": "10.48550/arXiv.2104.09209",
                "citation_count": 42,
                "journal": "New Journal of Physics",
                "journal_sjr": 0.785,
                "journal_sjr_quartile": 1,
                "journal_category": "Physics and Astronomy (Q1)",
            }
        )
        + "\n"
    )

    feedback_dir = tmp_path / "feedback"
    feedback_dir.mkdir()
    # one record already on disk in the OLD shape: no journal fields at all,
    # doi/citations already set. feedback_id must match what the run derives
    # (paper stem '-' bare-string prompt id P01).
    stale = {
        "paper_id": "paper1",
        "doi": "10.48550/arXiv.2104.09209",
        "prompt_id": "P01",
        "feedback_id": "paper1-P01",
        "feedback": "old critique text",
        "originality_score": 3,
        "overall_paper_score": 4,
        "impact_score": 5,
        "prompt_title": "rate the paper",
        "model": "sonnet",
        "created_at": "t",
        "citations": 42,
        "warnings": [],
        "format_issues": [],
    }
    (feedback_dir / "evaluations.jsonl").write_text(
        json.dumps(stale, ensure_ascii=False) + "\n"
    )

    # assert the agent is never re-run -- a refresh, not a re-evaluation
    agent_calls: list[str] = []
    monkeypatch.setattr(
        evaluator,
        "evaluate_one",
        lambda prompt, read_ref, options: agent_calls.append(prompt.id)
        or (
            "OK.\n\n```json\n"
            '{"originality_score": 3, "overall_paper_score": 4, '
            '"impact_score": 5}\n```',
            [],
        ),
    )
    monkeypatch.setattr(
        evaluator, "discover_papers", lambda d: [Path(d) / "paper1.pdf"]
    )
    monkeypatch.setattr(evaluator, "extract_doi", lambda p: None)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli.main(
            [
                "eval",
                "--papers-dir",
                str(papers),
                "--system",
                str(system),
                "--catalog",
                str(prompt_catalog),
                "--annotated",
                str(data_catalog),
                "--feedback-dir",
                str(feedback_dir),
            ]
        )
    assert rc == 0
    # the agent was skipped, not re-run
    assert agent_calls == []

    rows = [
        json.loads(line)
        for line in (feedback_dir / "evaluations.jsonl")
        .read_text()
        .splitlines()
        if line.strip()
    ]
    # still exactly one record (no duplicate appended on rewrite)
    assert len(rows) == 1
    rec = rows[0]
    # the pre-existing values are preserved (feedback body, scores, citations)
    assert rec["feedback"] == "old critique text"
    assert rec["impact_score"] == 5
    assert rec["citations"] == 42
    # and the missing catalogue fields were filled in from the catalogue
    assert rec["journal"] == "New Journal of Physics"
    assert rec["journal_sjr"] == 0.785
    assert rec["journal_sjr_quartile"] == 1
    assert rec["journal_category"] == "Physics and Astronomy (Q1)"
    assert "refreshed 1 existing record" in buf.getvalue()


def test_eval_refresh_is_one_way_no_override(tmp_path, monkeypatch):
    """Refresh must never stomp a value a record already has (only fill
    nulls). A record that already carries a journal keeps it even if the
    catalogue says something different -- the catalogue is a backfill
    source, not an override for agent-produced data."""
    import json
    from pathlib import Path

    from feedback_evaluator import cli

    papers = tmp_path / "pdfs"
    papers.mkdir()
    (papers / "paper1.pdf").write_bytes(b"%PDF-1.4 fake")

    system = tmp_path / "system.md"
    system.write_text("You critique papers.\n")
    prompt_catalog = tmp_path / "catalog.yaml"
    prompt_catalog.write_text("- prompt: rate the paper\n")

    data_catalog = tmp_path / "data.jsonl"
    data_catalog.write_text(
        json.dumps(
            {
                "paper_id": "paper1",
                "doi": "10.48550/arXiv.2104.09209",
                "citation_count": 42,
                "journal": "Should-Not-Win",
                "journal_sjr": 9.9,
                "journal_sjr_quartile": 4,
                "journal_category": "Wrong",
            }
        )
        + "\n"
    )

    feedback_dir = tmp_path / "feedback"
    feedback_dir.mkdir()
    existing = {
        "paper_id": "paper1",
        "doi": "10.48550/arXiv.2104.09209",
        "prompt_id": "P01",
        "feedback_id": "paper1-P01",
        "feedback": "text",
        "originality_score": 3,
        "overall_paper_score": 4,
        "impact_score": 5,
        "prompt_title": "rate the paper",
        "model": "sonnet",
        "created_at": "t",
        "citations": 42,
        "journal": "Kept-Not-Overridden",
        "journal_sjr": 0.5,
        "journal_sjr_quartile": 2,
        "journal_category": "Right Category",
        "warnings": [],
        "format_issues": [],
    }
    (feedback_dir / "evaluations.jsonl").write_text(
        json.dumps(existing, ensure_ascii=False) + "\n"
    )

    monkeypatch.setattr(evaluator, "evaluate_one", raise_on_call)
    monkeypatch.setattr(
        evaluator, "discover_papers", lambda d: [Path(d) / "paper1.pdf"]
    )
    monkeypatch.setattr(evaluator, "extract_doi", lambda p: None)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli.main(
            [
                "eval",
                "--papers-dir",
                str(papers),
                "--system",
                str(system),
                "--catalog",
                str(prompt_catalog),
                "--annotated",
                str(data_catalog),
                "--feedback-dir",
                str(feedback_dir),
            ]
        )
    assert rc == 0
    rec = json.loads(
        (feedback_dir / "evaluations.jsonl").read_text().splitlines()[0]
    )
    # nothing was overridden: the record's existing journal values survive
    assert rec["journal"] == "Kept-Not-Overridden"
    assert rec["journal_sjr"] == 0.5
    assert rec["journal_sjr_quartile"] == 2
    assert rec["journal_category"] == "Right Category"


def raise_on_call(prompt, read_ref, options):
    raise AssertionError("the agent must not run during a pure refresh")
