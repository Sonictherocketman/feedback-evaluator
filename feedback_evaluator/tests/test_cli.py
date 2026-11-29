import pytest

from feedback_evaluator import cli
from feedback_evaluator.compare import build_report


def test_cli_parses_all_subcommands():
    p = cli.build_parser()
    args = p.parse_args(
        ["annotate", "--papers", "papers.jsonl", "--out", "out.jsonl"]
    )
    assert args.command == "annotate"
    assert args.papers.name == "papers.jsonl" and args.out.name == "out.jsonl"
    args = p.parse_args(["eval", "--model", "opus", "--resume"])
    assert args.command == "eval" and args.model == "opus" and args.resume
    args = p.parse_args(
        [
            "embed",
            "--embed-url",
            "http://x/v1",
            "--api-key",
            "k",
            "--model",
            "m",
            "--batch-size",
            "4",
        ]
    )
    assert args.command == "embed" and args.api_key == "k"
    assert args.batch_size == 4
    args = p.parse_args(["compare", "--within-papers"])
    assert args.command == "compare" and args.within_papers
    with pytest.raises(SystemExit):
        p.parse_args([])  # subcommand required


def test_cli_extract_delegates(monkeypatch, tmp_path):
    from feedback_evaluator import extract

    calls = {}

    def fake_run(**kwargs):
        calls.update(kwargs)
        return 0

    monkeypatch.setattr(extract, "run", fake_run)
    rc = cli.main(
        [
            "extract",
            "--papers-dir",
            str(tmp_path),
            "--text-dir",
            str(tmp_path / "text"),
        ]
    )
    assert rc == 0
    assert calls["papers_dir"] == tmp_path


def test_cli_annotate_delegates(monkeypatch, tmp_path):
    from feedback_evaluator import annotate

    calls = {}

    def fake_run(**kwargs):
        calls.update(kwargs)
        return 0

    monkeypatch.setattr(annotate, "run", fake_run)
    rc = cli.main(
        [
            "annotate",
            "--papers",
            str(tmp_path / "papers.jsonl"),
            "--out",
            str(tmp_path / "out.jsonl"),
        ]
    )
    assert rc == 0
    assert calls["papers"] == tmp_path / "papers.jsonl"
    assert calls["out"] == tmp_path / "out.jsonl"


def test_cli_eval_delegates(monkeypatch, tmp_path):
    """eval dispatches to evaluator.run with the right values."""
    from feedback_evaluator import evaluator

    calls = {}

    def fake_run(**kwargs):
        calls.update(kwargs)
        return 0

    monkeypatch.setattr(evaluator, "run", fake_run)
    rc = cli.main(
        [
            "eval",
            "--papers-dir",
            str(tmp_path),
            "--model",
            "haiku",
            "--annotated",
            str(tmp_path / "catalog.jsonl"),
            "--text-dir",
            str(tmp_path / "text"),
        ]
    )
    assert rc == 0
    assert calls["papers_dir"] == tmp_path
    assert calls["model"] == "haiku"
    assert calls["system"].name == "system.md"
    assert calls["catalog"].name == "catalog.yaml"
    assert calls["annotated_catalog"].name == "catalog.jsonl"
    assert calls["text_dir"].name == "text"


def test_cli_eval_without_annotated_passes_none(monkeypatch, tmp_path):
    """--annotated omitted -> None (eval falls back to PDF DOI scan only)."""
    from feedback_evaluator import evaluator

    calls = {}

    def fake_run(**kwargs):
        calls.update(kwargs)
        return 0

    monkeypatch.setattr(evaluator, "run", fake_run)
    rc = cli.main(["eval", "--papers-dir", str(tmp_path)])
    assert rc == 0
    assert calls["annotated_catalog"] is None


def test_cli_embed_env_defaults(monkeypatch, tmp_path):
    from feedback_evaluator import embedding

    calls = {}

    def fake_run(**kwargs):
        calls.update(kwargs)
        return 0

    monkeypatch.setattr(embedding, "run", fake_run)
    monkeypatch.setenv("EMBED_URL", "http://envhost/v1")
    monkeypatch.setenv("EMBED_MODEL", "envmodel")
    monkeypatch.setenv("EMBED_API_KEY", "envkey")
    rc = cli.main(["embed"])
    assert rc == 0
    assert calls["embed_url"] == "http://envhost/v1"
    assert calls["model"] == "envmodel"
    assert calls["api_key"] == "envkey"


def test_cli_compare_delegates(monkeypatch, tmp_path):
    from feedback_evaluator import compare as cmp

    calls = {}

    def fake_run(**kwargs):
        calls.update(kwargs)
        return 0

    monkeypatch.setattr(cmp, "run", fake_run)
    rc = cli.main(["compare"])
    assert rc == 0
    assert calls["within_papers"] is False
    assert calls["embeddings_file"].name == "embeddings.jsonl"

    # compare against build_report stays coherent: the report it writes is
    # what build_report returns.
    report = build_report(
        [
            {"id": "a", "paper": "p", "vector": [1, 0]},
            {"id": "b", "paper": "p", "vector": [0, 1]},
        ]
    )
    assert report["cosine_stats"]["values"]["mean"] == 0.0
