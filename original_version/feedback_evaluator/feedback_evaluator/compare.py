"""``feedback_evaluator compare`` — measure similarity across the embeddings.

Loads ``embeddings/embeddings.jsonl``, L2-normalizes the vectors with
numpy, and computes all pairwise cosine similarities. Reports overall
stats, the full pair list (each pair carries its paper ids/DOIs, its
prompt ids plus a ``same_prompt`` flag, and the human/LLM impact
metrics), and per-paper coherence. Writes ``results/overlap_report.json``.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import is_number, iter_jsonl, utc_now_iso, write_text_atomic

_VERSION_SUFFIX = re.compile(r"v\d+$")

# all-pair mode caps here (n choose 2 rows past this); beyond it, use
# --within-papers
ALL_PAIR_UNIT_LIMIT = 10_000


def chain_id_of(paper: str) -> str:
    """A paper's version chain: the id with the trailing version
    stripped ("1505.04951v2" -> "1505.04951"). A paper whose id has no
    version suffix is a chain of one (its own id)."""
    return _VERSION_SUFFIX.sub("", paper)


# Self-documenting descriptions for the wrapped report sections.
# `unit_pairs` is the raw unit-to-unit list and is not wrapped or
# documented here. Each value is {key: one-line meaning}.
_SECTION_META: dict[str, dict] = {
    "cosine_stats": {
        "section": "Distribution of every unit-to-unit cosine similarity "
        "in the `unit_pairs` list (all pairs in scope).",
        "mean": "Arithmetic mean of all cosine values.",
        "median": "Median cosine.",
        "p05": "5th percentile.",
        "p95": "95th percentile.",
        "min": "Smallest cosine.",
        "max": "Largest cosine.",
    },
    "cosine_split": {
        "section": "Cosine distribution split on `same_paper`. "
        "`within_paper` covers same-paper unit pairs (different prompts of "
        "one paper); `between_paper` covers cross-paper pairs.",
        "within_paper": "Same statistics shape as `cosine_stats`, over "
        "same-paper pairs only.",
        "between_paper": "Same statistics shape, over cross-paper pairs "
        "only.",
        "mean_within_vs_between": "Ratio of the within mean cosine to the "
        "between mean cosine; absent if either side is empty or the "
        "between mean is 0. > 1 means a paper's feedback looks more like "
        "itself than like other papers' feedback.",
    },
    "paper_pairs": {
        "section": "One row per unordered pair of distinct papers, with "
        "per-prompt data collapsed. Sorted by mean_cosine, descending.",
        "paper_a": "First paper's id (versions of the same base id have "
        "different ids, e.g. p1v1 vs p1v2).",
        "paper_b": "Second paper's id.",
        "doi_a": "DOI of paper_a from the catalogue (null if the "
        "paper has none).",
        "doi_b": "DOI of paper_b.",
        "same_chain": "True when the two papers are versions of the same "
        "base arXiv id (paper id minus its trailing vN). Distinct papers, "
        "so this is true only within a version chain.",
        "chain": "The shared base id when `same_chain`, else null.",
        "avg_llm_impact_a": "Paper a's mean LLM impact score over its "
        "prompts (impact_score in the eval record).",
        "avg_llm_impact_b": "Paper b's mean LLM impact score over its "
        "prompts.",
        "avg_x_llm_impact": "|avg_llm_impact_a - avg_llm_impact_b|; null "
        "if either side is missing.",
        "human_impact_a": "Paper a's citation count (a paper-level "
        "constant; no averaging).",
        "human_impact_b": "Paper b's citation count.",
        "x_human_impact": "|human_impact_a - human_impact_b|; null if "
        "either count is missing.",
        "mean_cosine": "Mean L2-normalized cosine over every unit in "
        "paper_a x every unit in paper_b.",
        "total_human_impact": "human_impact_a + human_impact_b (known when "
        "either count is known).",
    },
    "papers": {
        "section": "One row per paper: its unit count and the values the "
        "per-paper plots read (a list, like the other sections).",
        "paper": "The paper id this row describes (the join key).",
        "chain": "The version chain the paper belongs to (paper id minus "
        "its trailing vN).",
        "units": "How many prompts produced a unit for this paper.",
        "avg_llm_impact": "Mean LLM impact score over the paper's prompts "
        "(identical calculation to the paper_pairs avgs).",
        "citations": "The paper-level citation count from the catalogue.",
        "intra_paper_mean": "Mean cosine among the paper's own units "
        "(absent when the paper has fewer than 2 units).",
        "intra_paper_max": "Max such cosine.",
        "mean_closest_neighbor": "Each unit's cosine to its closest other "
        "unit in the same paper, averaged over the paper's units.",
    },
    "units": {
        "section": "The raw, un-aggregated input to every other section: "
        "one row per (paper, prompt) evaluation.",
        "id": "Unit id (<paper_id>#<feedback_id>).",
        "paper": "Paper id the unit belongs to.",
        "chain": "The version chain the paper belongs to (paper id minus "
        "its trailing vN). Different versions of the same paper share a "
        "chain; papers without a version suffix are their own singleton "
        "chain.",
        "prompt_id": "Catalogue prompt that produced this unit.",
        # all three follow the evaluator's 0-5 rubric (prompts/system.md):
        # 0 = none / unsound / no effect, 5 = the top of each scale.
        "llm_impact": "The LLM's per-prompt impact score (0-5; null if "
        "the eval produced no score).",
        "llm_originality": "The LLM's per-prompt originality score "
        "(0-5; null if absent).",
        "llm_overall": "The LLM's per-prompt overall-paper score (0-5; "
        "null if absent).",
    },
    "journals": {
        "section": "One row per venue that appears in the data, built from "
        "the per-unit `journal` fields: the venue-level SCImago metrics "
        "plus how much of the corpus each venue covers. `journal` in a "
        "unit or paper row is the key to this section; a null/absent row "
        "means the paper has no journal (e.g. arXiv-only preprint) or the "
        "venue was missing from the SCImago table.",
        "journal": "The venue title (the join key).",
        "journal_sjr": "SCImago S-journal rank for the venue (citation-"
        "weighted, higher = more cited relative to field size).",
        "journal_sjr_quartile": "SCImago best quartile, 1-4 (1 = top 25% "
        "of its category).",
        "journal_category": "The venue's (primary) SCImago subject "
        "category, e.g. 'Physics, nuclear'.",
        "papers": "How many papers in the data are published in this "
        "venue.",
        "units": "How many units (paper x prompt) carry this venue.",
    },
}


def _with_meta(name: str, values: object) -> dict:
    """Wrap a derived report section as {meta, values} so a reader can
    tell what the values are without knowing the code. `unit_pairs`
    stays a bare list and is never wrapped."""
    return {"meta": _SECTION_META[name], "values": values}


def _statistics(scores: list[float]) -> dict:
    s = np.asarray(scores) if scores else np.array([np.nan])
    return {
        "mean": float(s.mean()),
        "median": float(np.median(s)),
        "p05": float(np.percentile(s, 5)),
        "p95": float(np.percentile(s, 95)),
        "min": float(s.min()),
        "max": float(s.max()),
    }


def _impact_total_diff(a: float | None, b: float | None):
    """(total, diff) for two possibly-missing impact metrics.

    total is the sum, known when *at least one* side is (a paper-level
    value — e.g. citations — adds up even when a side is missing); diff
    is the absolute difference, known only when *both* sides are. Rounding
    to 6 is a no-op on the integer citations and trims the float llm
    scores, so it serves both callers. (None, None) in -> (None, None) out.
    """
    total = None
    if a is not None or b is not None:
        total = round((a or 0) + (b or 0), 6)
    diff = None
    if a is not None and b is not None:
        diff = round(abs(a - b), 6)
    return total, diff


def pair_impact(a_unit: dict, b_unit: dict, citations: dict) -> dict:
    """Impact metrics for two units, always populated where possible.

    * total_human_impact: sum of the two papers' citation counts (a
      paper-level value; known when either paper has a count).
    * x_human_impact: abs diff of the two papers' citation counts
      (None if either is missing).
    * total_llm_impact: sum of the two units' impact_score (numeric
      when both are).
    * x_llm_impact: abs diff of the two units' impact_score (None
      when either is missing).
    * same_prompt: bool, for convenient filtering.

    Same-paper rows (different prompts) are the control for
    prompt-variability; cross-paper same-prompt rows are the treatment
    comparison — the ``same_paper``/``same_prompt`` row fields let
    the analysis stage filter either way.
    """
    a_cit = citations.get(a_unit["paper"])
    b_cit = citations.get(b_unit["paper"])
    total_human, x_human = _impact_total_diff(a_cit, b_cit)

    a_prompt = a_unit.get("prompt_id")
    b_prompt = b_unit.get("prompt_id")
    a_imp = a_unit.get("impact_score")
    b_imp = b_unit.get("impact_score")
    # require both numeric: a non-numeric score is missing, not a 0
    if is_number(a_imp) and is_number(b_imp):
        total_llm, x_llm = _impact_total_diff(a_imp, b_imp)
    else:
        total_llm = x_llm = None
    return {
        "total_human_impact": total_human,
        "x_human_impact": x_human,
        "total_llm_impact": total_llm,
        "x_llm_impact": x_llm,
        "same_prompt": bool(a_prompt) and a_prompt == b_prompt,
    }


def avg_impact_by_paper(records: list[dict]) -> dict[str, float | None]:
    """Each paper's mean impact_score, averaged over its prompts (only
    scoring the units that actually have one)."""
    sums: dict[str, list[float]] = defaultdict(list)
    for r in records:
        imp = r.get("impact_score")
        if is_number(imp):
            sums[r["paper"]].append(imp)
    return {
        paper: round(float(np.mean(vals)), 6) for paper, vals in sums.items()
    }


def build_paper_pairs(
    matrix: np.ndarray,
    idx_by_paper: dict[str, list[int]],
    *,
    doi_by_paper: dict[str, str | None],
    citations_by_paper: dict[str, int | None],
    avg_impact: dict[str, float | None],
) -> list[dict]:
    """Paper-level view: one row per *pair of distinct papers*, with the
    LLM impact averaged over prompts (so prompt-wording variance is
    smoothed out) and the mean cross-paper overlap between the two
    papers. Complements ``unit_pairs`` (the raw unit-level data) — the
    raw rows stay for the underlying per-prompt analysis.
    """
    papers = sorted(idx_by_paper)
    rows: list[dict] = []
    for ai in range(len(papers)):
        for bi in range(ai + 1, len(papers)):
            pa, pb = papers[ai], papers[bi]
            # distinct papers, so same_chain means "different versions of
            # the same arXiv paper"; chain is null for cross-chain pairs
            chain_a = chain_id_of(pa)
            same_chain = chain_id_of(pb) == chain_a
            ia, ib = np.asarray(idx_by_paper[pa]), np.asarray(idx_by_paper[pb])
            # mean cosine over all (unit in pa, unit in pb) combinations
            cross = matrix[ia][:, :] @ matrix[ib].T
            mean_cos = float(cross.mean())
            a_imp = avg_impact.get(pa)
            b_imp = avg_impact.get(pb)
            # avg impact is already None when a paper has no scored prompts,
            # so the diff is None unless both papers were scored
            _total, avg_x = _impact_total_diff(a_imp, b_imp)
            a_cit, b_cit = (
                citations_by_paper.get(pa),
                citations_by_paper.get(pb),
            )
            # human impact is a paper-level value (citations), so there's
            # no prompt variance to average over for a/b
            total_human, x_human = _impact_total_diff(a_cit, b_cit)
            rows.append(
                {
                    "paper_a": pa,
                    "paper_b": pb,
                    "doi_a": doi_by_paper.get(pa),
                    "doi_b": doi_by_paper.get(pb),
                    "same_chain": same_chain,
                    "chain": chain_a if same_chain else None,
                    "avg_llm_impact_a": a_imp,
                    "avg_llm_impact_b": b_imp,
                    "avg_x_llm_impact": avg_x,
                    "human_impact_a": a_cit,
                    "human_impact_b": b_cit,
                    "x_human_impact": x_human,
                    "mean_cosine": round(mean_cos, 6),
                    "total_human_impact": total_human,
                }
            )
    return rows


def build_report(
    records: list[dict],
    *,
    within_papers: bool = False,
) -> dict:
    """Compute the overlap report over embedding records (each with
    'id', 'paper', 'vector'). Pure: returns a dict, writes nothing."""
    if len(records) < 2:
        raise ValueError("need at least 2 embeddings to compare")

    matrix = np.asarray([r["vector"] for r in records], dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.where(norms == 0, 1.0, norms)

    idx_by_paper: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        idx_by_paper[r["paper"]].append(i)
    n = len(records)
    papers = sorted(idx_by_paper)
    doi_by_paper = {
        paper: next(
            (
                r.get("doi")
                for r in records
                if r["paper"] == paper and r.get("doi")
            ),
            None,
        )
        for paper in papers
    }

    if not within_papers and n > ALL_PAIR_UNIT_LIMIT:
        raise ValueError(
            f"all-pair mode: {n} units too many; " "use --within-papers"
        )

    # per-unit view for the per-prompt chart (raw LLM scores per
    # paper/prompt; the R script joins citations from `papers`). All
    # three of the evaluator's LLM scores are carried so analyses can
    # compare them unit by unit. `chain` is the version chain the paper
    # belongs to (paper id minus its trailing vN), so within-chain
    # analyses don't have to re-derive it.
    unit_rows = [
        {
            "id": r["id"],
            "paper": r["paper"],
            "chain": chain_id_of(r["paper"]),
            "prompt_id": r.get("prompt_id"),
            "llm_impact": r.get("impact_score"),
            "llm_originality": r.get("originality_score"),
            "llm_overall": r.get("overall_paper_score"),
            # venue-level SCImago metrics (a paper constant, same across all
            # its units); `journal` is the key to the per-journal view
            "journal": r.get("journal"),
            "journal_sjr": r.get("journal_sjr"),
            "journal_sjr_quartile": r.get("journal_sjr_quartile"),
            "journal_category": r.get("journal_category"),
        }
        for r in records
    ]

    # paper-level citation count (first non-null value for the paper)
    citations_by_paper: dict[str, int | None] = {}
    for r in records:
        if r.get("citations") is not None:
            citations_by_paper.setdefault(r["paper"], r["citations"])
    for paper in papers:
        citations_by_paper.setdefault(paper, None)

    pair_rows: list[dict] = []
    all_scores: list[float] = []

    def _compute_pair_scores(indices: np.ndarray) -> None:
        sub = matrix[indices]
        triu = np.triu_indices(len(indices), k=1)
        scores = np.einsum("md,md->m", sub[triu[0]], sub[triu[1]])
        for (a, b), s in zip(zip(*triu), scores):
            i, j = int(indices[a]), int(indices[b])
            s = float(s)
            a_rec, b_rec = records[i], records[j]
            same = a_rec["paper"] == b_rec["paper"]
            all_scores.append(s)
            chain_a = chain_id_of(a_rec["paper"])
            same_chain = chain_id_of(b_rec["paper"]) == chain_a
            # per-side venue (a paper constant; key to the `journals`
            # section), grouped with the other a/b join keys
            row = {
                "a": a_rec["id"],
                "b": b_rec["id"],
                "paper_a": a_rec["paper"],
                "paper_b": b_rec["paper"],
                "doi_a": doi_by_paper.get(a_rec["paper"]),
                "doi_b": doi_by_paper.get(b_rec["paper"]),
                "journal_a": a_rec.get("journal"),
                "journal_b": b_rec.get("journal"),
                "prompt_a": a_rec.get("prompt_id"),
                "prompt_b": b_rec.get("prompt_id"),
                "same_paper": same,
                "same_chain": same_chain,
                "chain": chain_a if same_chain else None,
                "cosine": round(s, 6),
            }
            row.update(pair_impact(a_rec, b_rec, citations_by_paper))
            pair_rows.append(row)

    if within_papers:
        for indices in idx_by_paper.values():
            if len(indices) >= 2:
                _compute_pair_scores(np.asarray(indices))
    else:
        _compute_pair_scores(np.arange(n))

    report = {
        "created_at": utc_now_iso(),
        "paper_ids": papers,
        "chain_ids": sorted({chain_id_of(p) for p in papers}),
        "papers_dois": {k: v for k, v in doi_by_paper.items()},
        "scope": "within-papers" if within_papers else "all-pairs",
        "n_pairs": len(all_scores),
        "cosine_stats": _statistics(all_scores),
    }

    # unit_pairs is the raw unit-to-unit data and stays a bare list.
    # Every other section (per-paper stats as `papers`, the two
    # distributions, paper_pairs, units) is a derived summary/subset,
    # wrapped as {meta, values}: meta says what the values are (and what
    # each field means), values is the data itself in its previous shape.
    report["unit_pairs"] = sorted(pair_rows, key=lambda r: -r["cosine"])

    # within- vs between-paper variance of the cosine: the same split the
    # pair rows already carry in `same_paper`. Same-paper pairs (different
    # prompts of one paper) are the within-paper control; cross-paper pairs
    # are the between-paper comparison. Missing on whichever side is empty
    # (no same-paper pairs in a one-prompt-per-paper run, or none of them
    # at all in --within-papers mode).
    within = [r["cosine"] for r in pair_rows if r["same_paper"]]
    between = [r["cosine"] for r in pair_rows if not r["same_paper"]]
    split = {}
    if within:
        split["within_paper"] = _statistics(within)
    if between:
        split["between_paper"] = _statistics(between)
    if within and between:
        b_mean = float(np.mean(between))
        if b_mean != 0.0:
            split["mean_within_vs_between"] = round(
                float(np.mean(within) / b_mean), 6
            )
    report["cosine_split"] = split

    avg_impact = avg_impact_by_paper(records)

    # paper-level view: impact averaged over prompts, each paper vs every
    # other — the "smoother" series for plotting against overlap
    report["paper_pairs"] = sorted(
        build_paper_pairs(
            matrix,
            idx_by_paper,
            doi_by_paper=doi_by_paper,
            citations_by_paper=citations_by_paper,
            avg_impact=avg_impact,
        ),
        key=lambda r: -(r["mean_cosine"] or 0),
    )

    # one row per paper (a list, like the other sections); each row keeps
    # its paper id so the R scripts can join by `paper`. Rows have variable
    # keys — the intra_paper_* coherence stats only appear for papers with
    # >= 2 units — so the R side unions them (bind_rows).
    per_paper = []
    # venue-level metrics (a paper constant) + the per-venue aggregate
    first_by_paper = {p: records[i[0]] for p, i in idx_by_paper.items()}
    for paper, indices in sorted(idx_by_paper.items()):
        rec0 = first_by_paper[paper]
        stats = {
            "paper": paper,
            "chain": chain_id_of(paper),
            "units": len(indices),
            # same averages as paper_pairs: mean impact_score over the
            # prompts, and the paper-level citation count
            "avg_llm_impact": avg_impact.get(paper),
            "citations": citations_by_paper.get(paper),
            # venue (key to the `journals` section); the per-venue metrics
            # are carried there, not repeated on every paper row
            "journal": rec0.get("journal"),
        }
        if len(indices) >= 2:
            # recompute the within-paper block from the (indexed) matrix
            # rather than pulling out of unit_pairs: mean_closest_neighbor
            # needs the full per-unit sub-matrix, not the flattened pair
            # list, and it keeps this paper's stats independent of the
            # pair-assembly step above.
            sub = matrix[np.asarray(indices)]
            d = sub @ sub.T
            upper = np.triu_indices(len(indices), k=1)
            intra = d[upper]
            stats["intra_paper_mean"] = float(intra.mean())
            stats["intra_paper_max"] = float(intra.max())
            no_diag = np.where(np.eye(len(indices), dtype=bool), -np.inf, d)
            stats["mean_closest_neighbor"] = float(
                np.nanmax(no_diag, axis=1).mean()
            )
        per_paper.append(stats)
    report["papers"] = per_paper
    report["units"] = unit_rows

    # one row per venue: the SCImago metrics are venue-constant, so collapse
    # the per-unit journal fields to the distinct venues present, and count
    # how many papers/units each venue covers. Null venues (no journal /
    # not in SCImago) don't form a row — the unit/paper rows keep their
    # null so the join is a lookup, not a filter.
    journals: dict[str, dict] = {}
    for u in unit_rows:
        j = u.get("journal")
        if j is None:
            continue
        # note: journals.get(j, ...) would return-but-not-insert the
        # default, so seed explicitly on first sight
        row = journals.get(j)
        if row is None:
            row = {
                "journal": j,
                "journal_sjr": u.get("journal_sjr"),
                "journal_sjr_quartile": u.get("journal_sjr_quartile"),
                "journal_category": u.get("journal_category"),
                "_papers": set(),
                "units": 0,
            }
            journals[j] = row
        row["_papers"].add(u["paper"])
        row["units"] += 1
    report["journals"] = sorted(
        (
            {
                **{k: v for k, v in r.items() if k != "_papers"},
                "papers": len(r["_papers"]),
            }
            for r in journals.values()
        ),
        key=lambda r: (-(r["journal_sjr"] or -1), r["journal"]),
    )

    # every section documented in _SECTION_META is wrapped {meta, values};
    # unit_pairs is the lone bare list and is not a key there. The dict's
    # keys are the single source for the wrapper — add a section there and
    # it is picked up automatically.
    for name in _SECTION_META:
        report[name] = _with_meta(name, report[name])
    return report


def print_report(report: dict) -> None:
    stats = report["cosine_stats"]["values"]
    print(f"\nCosine stats ({report['n_pairs']} pairs):")
    print(
        f"  mean={stats['mean']:.4f} median={stats['median']:.4f} "
        f"p05={stats['p05']:.4f} p95={stats['p95']:.4f} "
        f"min={stats['min']:.4f} max={stats['max']:.4f}"
    )


def run(
    *,
    embeddings_file,
    out_dir,
    within_papers=False,
) -> int:
    """Compute and write the overlap report. 0 on success, 1 on failure."""
    embeddings_file = Path(embeddings_file)
    if not embeddings_file.is_file():
        print(f"error: embeddings file not found: {embeddings_file}")
        return 1
    records = list(iter_jsonl(embeddings_file))
    print(
        f"Loaded {len(records)} embeddings "
        f"({'within-paper' if within_papers else 'all-pair'} mode)"
    )
    try:
        report = build_report(records, within_papers=within_papers)
    except ValueError as exc:
        print(f"error: {exc}")
        return 1
    print_report(report)

    out_path = Path(out_dir) / "overlap_report.json"
    write_text_atomic(
        out_path, json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    print(f"\nReport: {out_path}")
    return 0
