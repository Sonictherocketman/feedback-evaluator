# Open items (non-blocking)

Things I hit while re-implementing that don't stop the pipeline, written down so
they're easy to pick up. Line numbers point at the re-implemented code under
`feedback_evaluator/`.

## 1. `unit_pairs` rows have two fields the on-disk reference report lacks

My `compare` output, run against the original data, is **structurally identical**
to `original_version/data/versions/results/overlap_report.json`: same 13
top-level keys, same row counts in every section (51681 `unit_pairs`, 322
`units`, 23 `papers`, 253 `paper_pairs`, 1 `journals`), and byte-equal
`cosine_stats`. The only difference is that my `unit_pairs` rows carry two extra
fields, `journal_a` and `journal_b`, that the reference file's rows do not.

I kept those fields because both the original **code** and the original
**schema test** declare them — the on-disk reference file was written by an older
revision that pre-dates them. So the code (which is the source of truth we were
asked to lock) is faithful, and the reference file is the outlier.

- where it's built: `feedback_evaluator/compare.py:402-403`
- where it's locked: `feedback_evaluator/schema.py:185-186`
  (`REPORT_SECTION_ROW_KEYS["unit_pairs"]`)

**Question:** is `journal_a`/`journal_b` on the per-pair rows something you want
kept? They're the two journals in each unit-to-unit pair. If you'd rather the
report match the on-disk file exactly (and drop them), it's a two-line change in
`compare.py` plus one in the schema constant + test. Leaving as-is for now.

## 2. The network stages are tested offline, not against the live APIs

The sandbox firewall blocks `arXiv` and `api.semanticscholar.org` (both return
403), so three stages could only be exercised through their offline unit tests,
not a real run: `s2` (citation lookup), `fetch-pdfs.py` (arXiv PDF download),
and the live end-to-end of `eval`/`embed` (which need the Anthropic key + an
embedding server reachable out here).

Each has real coverage of the fiddly logic (bisection on a 400, retry/backoff,
resumability, schema conformance), but a first live run will still be the real
check. `make checks` is green without any of it.

## 3. Plotting: R, unwired this round — but the data files are verified to line up

No R code this round (the plots are R). `make plots` is a stub that prints where
the ready data lives. But I checked my pipeline's output **column-by-column**
against the 11 R scripts already in `original_version/scripts/`, so the hand-off
to the R round is turnkey. Where each script reads from:

**Read the compare report only** (`data/results/overlap_report.json`) — all
columns the scripts consume are present in my `compare` output:
- `plot-human-vs-llm-impact-by-paper.r` → `papers`: `paper`, `citations`,
  `avg_llm_impact` ✓
- `plot-human-vs-llm-impact-per-prompt.r` → `units` (`paper`, `llm_impact`) +
  `papers` (`paper`, `citations`) ✓
- `plot-x-impact-vs-overlap.r`, `plot-x-human-impact-vs-overlap.r`,
  `plot-version-overlap-vs-version.r` → `paper_pairs` (`paper_a`, `paper_b`,
  `mean_cosine`, `avg_x_llm_impact`, `x_human_impact`) ✓

**Read `data/embeddings/embeddings.jsonl` directly** — needs `paper`, `vector`,
and (for some) `impact_score`/`originality_score`/`overall_paper_score` +
`citations`; all in `EmbeddingRecord`:
- `plot-llm-metrics-vs-human-impact.r`, `paper-centroids-impact.r`,
  `impact-provenance.r` (also needs a catalog, see below), plus the shared helper
  `paper-pair-centered-overlap.R` (`paper`, `vector`) ✓

**Read a catalog JSONL directly** (the two age/correlation diagnostics). These
read the *raw* per-chain fields, not the flattened annotated record:
- `impact-provenance.r` → needs top-level `id` (base arXiv id) + a date from
  `s2.publicationDate` **or** the `versions[].created` fallback. My
  `data/catalog/chains.jsonl` / `versions.jsonl` have `id` + `versions[].created`
  → works off `versions.jsonl` via the fallback ✓
- `plot-citations.r` → needs `id` + `categories` + `citation_count` +
  `versions[].created` **all in one row**. ⚠ **This is the one real gap** — see below.

### The one gap: `plot-citations.r` wants a *merged* catalog

`plot-citations.r` (the citation-count-vs-paper-age scatter, a standalone
diagnostic) wants a single JSONL row per paper carrying the raw arXiv fields
(`id`, `categories`, `versions[].created`) **plus** the S2 `citation_count`. In
my pipeline those live in two different files:

- `data/catalog/versions.jsonl` (post-`expand`) has `id`, `categories`,
  `versions[].created` — but not `citation_count` (annotate hasn't run yet).
- `data/catalog/papers-annotated.jsonl` (post-`annotate`) has `citation_count` —
  but as a flattened `AnnotatedPaper` it drops `id`/`categories`/`versions`
  (that's the locked schema; the per-paper record is intentionally what eval and
  the report need, not the raw chain).

So no single current file satisfies `plot-citations.r`. The original pipeline
had exactly this: `data/catalog/arxiv-w-s2-w-papers.200.jsonl` — an arXiv+S2
**merge**. Three ways to close it when the R round happens (pick one; none is R):
1. A tiny merge step: join `citation_count` from `papers-annotated.jsonl` back
   onto `versions.jsonl` by chain id → the merged file the original had.
2. Point the script at `versions.jsonl` and accept `citations = NA` for every
   point (it drops those rows, so the scatter would be empty — not useful).
3. Add `citation_count` back onto the raw chain record as a column (schema-free,
   since this feeds an R script, not the locked `AnnotatedPaper`).

Leaving as-is this round (the report + embeddings, which drive all the core
overlap/impact plots, are complete and verified). The version-chain metadata a
future plot might color by is already on every row (`chain`, `version`,
`version_position`, `n_versions`).

## 4. Review-agent findings: what I fixed, what I left

Two read-only review agents ran one pass over the new code (a design/code-quality
pass and a performance/architecture pass). I verified each finding against the
code before acting, because the user reads every line. Fixed in this round:

- **Removed a real bug the original code had and I'd faithfully ported:**
  `validate_feedback` range-checked only two of the three scores, but the
  prompt rubric (`prompts/system.md`) sets all three on a 0-5 scale. Now
  `impact_score` is checked too — `feedback_evaluator/evaluator.py:257`
  (loop over `SCORE_KEYS`), locked by a new test.
- **Dead code:** `annotate.py` had a `dropped` counter set to 0 that nothing ever
  incremented (its log clause was always false). Removed.
- **Duplicated helpers** folded into `common.py` as the single source:
  `coerce_int` / `coerce_float` (previously `_int_or_none` in annotate +
  `_coerce_*` in evaluator) and `quiet_pypdf()` (previously copy-pasted into
  both `doi.py` and `extract.py`).
- **Naming:** `journal.normalize()` → `journal.normalize_venue()` so it stops
  colliding with `annotate`'s own "normalize" stage.

Deliberately **not** changed, and why:

- **The perf agent's #1 claim is wrong.** It says `evaluations.jsonl` is
  "rewritten on every paper iteration (200×)". It isn't: the per-record write at
  `evaluator.py:569` is an `append_jsonl` (durability), the per-paper
  `write_text_atomic` at `evaluator.py:575` writes the **`.md`**, and the
  whole-file rewrite of `evaluations.jsonl` is the **single** call at
  `evaluator.py:593`, after the `for paper` loop closes. One write, not 200. No
  change.
- **Serial agent loop** (`evaluator.py:536`): the (paper × prompt) loop is
  strictly sequential. This is the dominant wall-clock cost — at the default
  200 × 14 = 2,800 agent runs it's roughly 14-70h serial. Concurrency (say 2-4
  way) would divide that, but it's a real behavioral change to the pipeline's
  slowest, resource-heavy stage, and I couldn't live-test it here (Sandbox
  firewall blocks the Anthropic endpoint, so only the offline tests run). Left
  serial per "keep the flow simple"; a follow-up if you want the speed —
  `anyio.create_task_group` around the existing per-pair work is the shape of it.
- **Embedding parallelism** (`embedding.py:152`): the per-batch POSTs are serial
  and the endpoint has no rate limit, so a small thread pool would be a cheap win.
  Small enough to add in a line later; held for the same "simple now" reason.
- **Structural splits** (`evaluator.run` at ~150 lines of orchestration, and
  `compare.py`'s 107-line `_SECTION_META` dict + helpers into a submodule): both
  are navigability niceties with no behavior change. I left them — splitting
  either is churn without a bug, and the modules are readable top-to-bottom as
  they are. Say the word and I'll carve them.

Net: `make checks` is green (95 tests, 92% coverage, black-clean); the report
format against the reference is unchanged by these edits (they touch helpers,
validation, and naming only — not the output field sets the schema locks).
