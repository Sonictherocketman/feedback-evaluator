"""``feedback_evaluator eval`` — critique papers with agent sessions.

Each (paper, prompt) pair is evaluated by one agent session. The system
prompt comes from a markdown file; the question prompts from a YAML
catalogue. The agent reads the paper itself (text extraction preferred,
else the PDF) and ends its reply with a fenced ```` ```json ```` block of
three scores.

``eval`` joins each paper to its *annotated catalog* row by the paper's
file stem (``<chain><version>``) to stamp the record with doi /
citations / the SCImago journal fields. That row is the single source of
venue and impact metadata, produced by the cleaning scripts + ``annotate``
— ``eval`` never re-derives it and never calls a network service here, so
this stage is pure compute over already-prepared data.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import anyio
import claude_agent_sdk
import yaml
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ResultMessage,
    TextBlock,
)

from .common import (
    append_jsonl,
    coerce_float,
    coerce_int,
    dump_jsonl,
    is_number,
    read_jsonl,
    utc_now_iso,
    write_text_atomic,
)
from .doi import extract_doi
from .schema import EvaluationRecord, SCORE_KEYS

DEFAULT_MODEL = "sonnet"

JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


@dataclass(frozen=True)
class Prompt:
    """One question from the catalogue."""

    id: str
    title: str
    prompt: str


def load_system_prompt(path: Path) -> str:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"system prompt file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"system prompt file is empty: {path}")
    return text.strip()


def load_catalog(path: Path) -> list[Prompt]:
    """YAML catalogue -> prompts. Entries are `{id, title, prompt}`
    mappings or bare strings (auto-ID'd by 1-based position: first ->
    P01). Ids must be unique."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"prompt catalogue not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        raise ValueError(f"catalogue is empty: {path}")
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise ValueError(f"catalogue must be a YAML list: {path}")

    prompts: list[Prompt] = []
    for position, item in enumerate(data, start=1):
        if isinstance(item, str):
            text = item.strip()
            if text:
                prompts.append(Prompt(f"P{position:02d}", text[:60], text))
        elif isinstance(item, dict):
            if not isinstance(item.get("prompt"), str):
                raise ValueError(
                    f"catalogue entry {position} is missing a string "
                    f"'prompt' field"
                )
            prompts.append(
                Prompt(
                    id=str(item.get("id") or f"P{position:02d}"),
                    title=str(item.get("title") or item["prompt"][:60]),
                    prompt=item["prompt"],
                )
            )
        else:
            raise ValueError(
                f"catalogue entry {position} must be a mapping with a "
                "string 'prompt' key, or a string"
            )
    _require_unique_ids(prompts, path)
    return prompts


def _require_unique_ids(prompts: list[Prompt], path: Path) -> None:
    seen: set[str] = set()
    dups: set[str] = set()
    for p in prompts:
        if p.id in seen:
            dups.add(p.id)
        seen.add(p.id)
    if dups:
        raise ValueError(f"duplicate prompt ids in {path}: {sorted(dups)}")


def load_annotated_catalog(path) -> dict[str, dict]:
    """Index the annotated catalog by paper stem (its file name minus
    ``.pdf``). The join for doi/citations/journal onto each record.

    The annotated row's ``paper_id`` is already the file stem, so the
    key is exactly what the paper's PDF/text file is named. An empty
    result (missing file, or rows without a paper_id) nulls every
    record's metadata — so return a flag-free dict and let the caller log
    the count.
    """
    if path is None:
        return {}
    path = Path(path)
    if not path.is_file():
        print(f"warning: annotated catalogue not found: {path}")
        return {}
    return {
        row["paper_id"]: row for row in read_jsonl(path) if row.get("paper_id")
    }


def _metadata_for(row: dict) -> dict:
    """The catalogue-derived fields on one record (doi/citations/journal).
    Empty strings become None so a missing venue never serialises as ''."""
    return {
        "doi": (row.get("doi") or None),
        "citations": coerce_int(row.get("citation_count")),
        "journal": (row.get("journal") or None),
        "journal_sjr": coerce_float(row.get("journal_sjr")),
        "journal_sjr_quartile": coerce_int(row.get("journal_sjr_quartile")),
        "journal_category": (row.get("journal_category") or None),
    }


def refresh_catalog_metadata(
    records: dict[str, EvaluationRecord],
    catalogue: dict[str, dict],
    out=print,
) -> set[str]:
    """Fill catalogue-derived fields on records missing them.

    A pair already in evaluations.jsonl is a resume skip, so it keeps
    whatever shape it was written with. If the catalog gained fields
    since (say, the SCImago journal columns) or an older code version
    left them null, the skipped record would stay stale forever. This
    copies any catalogue value onto a record whose field is still None
    — never the reverse, so it is idempotent and cannot stomp existing
    data. Returns the feedback_ids touched.
    """
    changed: set[str] = set()
    for rec in records.values():
        row = catalogue.get(rec.paper_id)
        if not row:
            continue
        updates = _metadata_for(row)
        for key, value in updates.items():
            if value is not None and getattr(rec, key) is None:
                setattr(rec, key, value)
                changed.add(rec.feedback_id)
    if changed:
        out(
            f"refreshed {len(changed)} existing record(s) from the "
            "catalogue (doi/citations/journal) without re-running the agent"
        )
    return changed


def coerce_score(value) -> float | int | None:
    """Best-effort numeric coercion; unusable values become None."""
    if is_number(value):
        return value
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def extract_scores(text: str) -> tuple[dict | None, str]:
    """Pull the last fenced scores block out of agent text.

    Returns (scores, body_without_block). The scores dict always carries
    every SCORE_KEY (missing values None); None overall means no valid
    scores block was found.
    """
    for match in reversed(list(JSON_BLOCK_RE.finditer(text))):
        try:
            candidate = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and any(
            key in candidate for key in SCORE_KEYS
        ):
            scores = {
                key: coerce_score(candidate.get(key)) for key in SCORE_KEYS
            }
            body = (text[: match.start()] + text[match.end() :]).strip()
            return scores, body
    return None, text.strip()


def validate_feedback(record: EvaluationRecord) -> list[dict]:
    """Hook: check a result record against the expected format.

    Returns a list of `{"kind", "detail"}` issues; empty means
    acceptable. The pipeline logs and stores issues but keeps the record,
    so any stricter validator can replace this function without touching
    the writer.
    """
    issues: list[dict] = []
    if not record.feedback.strip():
        issues.append({"kind": "empty", "detail": "feedback text is empty"})
    for key in SCORE_KEYS:
        value = getattr(record, key)
        if value is None:
            issues.append(
                {
                    "kind": "missing-score",
                    "detail": f"{key} is missing (no parseable scores block)",
                }
            )
        elif not is_number(value):
            issues.append(
                {
                    "kind": "bad-score",
                    "detail": f"{key} not numeric: {value!r}",
                }
            )
    for key in SCORE_KEYS:
        value = getattr(record, key)
        if is_number(value) and not 0 <= value <= 5:
            issues.append(
                {"kind": "score-range", "detail": f"{key}={value} outside 0-5"}
            )
    return issues


def build_agent_options(
    *, cwd: str, model: str, system_prompt: str
) -> ClaudeAgentOptions:
    return ClaudeAgentOptions(
        cwd=cwd,
        model=model,
        system_prompt=system_prompt,
        max_turns=40,
        permission_mode="dontAsk",
        allowed_tools=["Read", "Grep", "Glob", "Bash"],
        # The SDK reads the CLI's NDJSON stdout with a 1 MB per-message
        # buffer by default; a large paper read back as one tool result
        # exceeds it. Papers can run to ~13 MB of text.
        max_buffer_size=64 * 1024 * 1024,
        stderr=_forward_stderr,
        env={"IS_SANDBOX": "1"},
    )


def _forward_stderr(line: str) -> None:
    # The CLI logs "unrecognized_model" for proxy model ids even when
    # routing works; drop just those lines, pass the rest through.
    if "unrecognized_model" not in line:
        print(f"[claude] {line}", file=sys.stderr)


def evaluate_one(
    prompt_text: str, read_ref: str, options: ClaudeAgentOptions
) -> tuple[str, list[str]]:
    """Run one agent session for one (paper, prompt) pair.

    ``read_ref`` is the paper file (text extraction preferred, else the
    PDF) as a path relative to the agent's working directory.

    Returns (feedback_text, warnings); raises if the agent produced
    nothing at all.
    """
    read_hint = (
        " It is plain text extracted from the PDF: figures are absent and "
        "some math may be approximate; evaluate what is there."
        if read_ref.endswith(".txt")
        else ""
    )
    task = (
        f"Read the academic paper at the relative path `{read_ref}` "
        f"(your working directory is the project root){read_hint} Provide "
        "your evaluation of it.\n\n"
        f"Question to answer:\n{prompt_text}\n\n"
        "You are running non-interactively as part of a batch: never ask "
        "for confirmation, never offer to re-run anything, and answer "
        "the question directly. End your response with the required "
        "fenced ```json scores block."
    )

    text_chunks: list[str] = []
    failed = False
    subtype = ""
    errors: list[str] = []

    async def run() -> None:
        async for message in claude_agent_sdk.query(
            prompt=task, options=options
        ):
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, TextBlock) and block.text.strip():
                        text_chunks.append(block.text)
            elif isinstance(message, ResultMessage):
                nonlocal failed, subtype, errors
                failed = bool(message.is_error)
                if message.subtype:
                    subtype = message.subtype
                if message.errors:
                    errors = list(message.errors)

    anyio.run(run)
    warnings: list[str] = []
    if failed:
        warnings.append(f"agent failed: subtype={subtype}; errors={errors}")
    text = "\n\n".join(text_chunks).strip()
    if not text:
        raise RuntimeError(f"agent produced no output (subtype={subtype})")
    return text, warnings


def score_line(record: EvaluationRecord) -> str:
    """The ``> scores: ...`` meta line for one record."""
    values = ", ".join(
        f"{key}={'n/a' if getattr(record, key) is None else getattr(record, key)}"
        for key in SCORE_KEYS
    )
    return f"> scores: {values}"


def _meta_header(
    paper_id: str,
    model: str,
    doi: str | None,
    citations: int | None,
    journal: str | None,
    journal_sjr: float | None,
    journal_sjr_quartile: int | None,
) -> list[str]:
    """The ``- DOI:``/``- Journal:``/``- Citations:``/``- Model:`` meta
    block under the title (skipped by any section parser)."""
    sjr = journal_sjr
    lines = [f"# Feedback: {paper_id}", ""]
    quartile = journal_sjr_quartile
    if doi:
        lines.append(f"- DOI: {doi}")
    if journal:
        line = f"- Journal: {journal}"
        if quartile is not None:
            suffix = f" (SCImago Q{quartile}"
            if sjr:
                suffix += f", SJR {format(sjr, 'g')}"
            line += suffix + ")"
        lines.append(line)
    if citations is not None:
        lines.append(f"- Citations: {citations}")
    lines += [f"- Model: {model}", ""]
    return lines


def render_feedback_file(
    paper_id: str,
    prompts: list[Prompt],
    records: list[EvaluationRecord],
    failed_pairs: set[tuple[str, str]],
    model: str,
    doi: str | None = None,
    citations: int | None = None,
    journal: str | None = None,
    journal_sjr: float | None = None,
    journal_sjr_quartile: int | None = None,
) -> str:
    """Markdown for one paper's feedback file: one section per prompt,
    body from this run's records; failed pairs get a retry note."""
    by_feedback_id = {
        r.feedback_id: r for r in records if r.paper_id == paper_id
    }
    lines = _meta_header(
        paper_id,
        model,
        doi,
        citations,
        journal,
        journal_sjr,
        journal_sjr_quartile,
    )
    for prompt in prompts:
        feedback_id = f"{paper_id}-{prompt.id}"
        lines += [f"## [{feedback_id}] {prompt.title}", ""]
        record = by_feedback_id.get(feedback_id)
        if record is not None:
            lines.extend(f"> warning: {w}" for w in record.warnings)
            lines.append("")
            lines.append(record.feedback)
            lines.append("")
            lines.append(score_line(record))
        elif (paper_id, prompt.id) in failed_pairs:
            lines.append("_Evaluation failed (re-run to retry.)_")
        lines.append("")
    return "\n".join(lines)


def run(
    *,
    papers_dir,
    system,
    catalog,
    feedback_dir,
    model,
    annotated_catalog=None,
    text_dir=None,
    resume: bool = False,
    cwd: str = ".",
    out=print,
) -> int:
    """Execute the evaluation. Returns 0 on success, 1 if any pair failed.

    No ``**_`` catch-all: a kwarg typo at a call site would land in a
    grab-bag and silently disable a feature (this function once missed
    its data catalogue that way, nulling every doi/citations).
    """
    model = model or os.environ.get("CLAUDE_MODEL") or DEFAULT_MODEL
    papers = discover_papers(papers_dir)
    prompts = load_catalog(catalog)
    system_prompt = load_system_prompt(system)
    catalogue = load_annotated_catalog(annotated_catalog)

    # Log the join loudly: a missing file / wrong path / rows without a
    # paper_id all yield an empty catalogue and silently null every
    # record's doi/citations.
    out(f"catalogue: {len(catalogue)} row(s) loaded")
    unmatched = [p.name for p in papers if p.stem not in catalogue]
    if unmatched:
        out(
            f"warning: {len(unmatched)} paper(s) have no catalogue row "
            f"(doi/citations will be null), e.g. {unmatched[:3]}"
        )

    feedback_dir = Path(feedback_dir)
    feedback_dir.mkdir(parents=True, exist_ok=True)
    results_file = feedback_dir / "evaluations.jsonl"

    # resume: a pair already in evaluations.jsonl is skipped — re-running
    # is idempotent and a killed run continues where it left off.
    field_names = set(EvaluationRecord.__dataclass_fields__)
    records: dict[str, EvaluationRecord] = {}
    for stored in read_jsonl(results_file):
        rec = EvaluationRecord(
            **{k: v for k, v in stored.items() if k in field_names}
        )
        records[rec.feedback_id] = rec
    # The catalog may have gained fields since these records were written
    # (or an older code version left them null); a skipped pair never
    # re-runs the agent, so patch the missing values now. The file is
    # rewritten from the in-memory dict at the end.
    refresh_catalog_metadata(records, catalogue, out)
    failed_pairs: set[tuple[str, str]] = set()

    options = build_agent_options(
        cwd=cwd, model=model, system_prompt=system_prompt
    )
    out(
        f"Evaluating {len(papers)} x {len(prompts)} "
        f"= {len(papers) * len(prompts)} agent run(s) with {model}"
    )

    for paper in papers:
        paper_id = paper.stem
        row = catalogue.get(paper_id) or {}
        meta = _metadata_for(row)
        # fall back to scanning the PDF's first pages when no row carries a
        # doi (an annotated row whose doi is null still has a PDF)
        if not meta["doi"]:
            meta["doi"] = extract_doi(paper)
        # pass the model the text extraction if it exists, else the PDF
        read_ref = str(paper)
        if text_dir is not None:
            text_path = Path(text_dir) / f"{paper.stem}.txt"
            if text_path.is_file():
                read_ref = str(text_path)
        out(
            f"== {paper.name} -> {paper_id}.md"
            + (f"  doi={meta['doi']}" if meta["doi"] else "")
            + (
                f"  citations={meta['citations']}"
                if meta["citations"] is not None
                else ""
            )
            + ("" if read_ref.endswith(".pdf") else "  (text)")
        )
        for prompt in prompts:
            feedback_id = f"{paper_id}-{prompt.id}"
            if feedback_id in records:
                out(f"   [skip] {feedback_id}")
                continue
            started = time.monotonic()
            try:
                text, warnings = evaluate_one(prompt.prompt, read_ref, options)
            except Exception as exc:
                failed_pairs.add((paper_id, prompt.id))
                out(f"   [FAIL] {feedback_id}: {exc}")
                continue

            scores, body = extract_scores(text)
            new_record = EvaluationRecord(
                paper_id=paper_id,
                prompt_id=prompt.id,
                feedback_id=feedback_id,
                feedback=body,
                **{key: (scores or {}).get(key) for key in SCORE_KEYS},
                prompt_title=prompt.title,
                model=model,
                created_at=utc_now_iso(),
                **meta,
                warnings=warnings,
            )
            new_record.format_issues = validate_feedback(new_record)
            for issue in new_record.format_issues:
                out(
                    f"   [warn] {feedback_id}: {issue['kind']}: "
                    f"{issue['detail']}"
                )
            records[feedback_id] = new_record
            append_jsonl(results_file, asdict(new_record))
            out(
                f"   [ok  ] {feedback_id}: {len(body)} chars in "
                f"{time.monotonic() - started:.0f}s, scores={scores}"
            )

        write_text_atomic(
            feedback_dir / f"{paper_id}.md",
            render_feedback_file(
                paper_id,
                prompts,
                records.values(),
                failed_pairs,
                model,
                doi=meta["doi"],
                citations=meta["citations"],
                journal=meta["journal"],
                journal_sjr=meta["journal_sjr"],
                journal_sjr_quartile=meta["journal_sjr_quartile"],
            ),
        )

    # Persist the whole set, keyed by feedback_id (latest wins), so the
    # on-disk file matches what the .md renders and what embed compares.
    write_text_atomic(
        results_file, dump_jsonl(asdict(r) for r in records.values())
    )
    out(
        f"\nDone. Failed: {len(failed_pairs)}; {len(records)} records in "
        f"{results_file}"
    )
    return 1 if failed_pairs else 0


def discover_papers(directory) -> list[Path]:
    """Sorted ``*.pdf`` files in *directory*; raises if none found."""
    d = Path(directory)
    if not d.is_dir():
        raise FileNotFoundError(f"papers directory not found: {d}")
    pdfs = sorted(d.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"no PDFs found in {d}")
    return pdfs
