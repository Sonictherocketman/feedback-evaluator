# The paper-critique pipeline. `make help` prints this in order.
#
# The stages run top to bottom; each stage's output is the next stage's
# input. Bash does the file work (sample / download / annotate-SCImago /
# plot); the feedback_evaluator package does the compute (annotate, eval,
# embed, compare).
#
# Every target runs from the repo root (this Makefile's directory), so
# `make` works from any subdirectory.

ROOT   := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
PKG    := feedback_evaluator
PY     ?= python3
DATA   ?= $(ROOT)/data
PROMPTS ?= $(ROOT)/prompts
PLOTS  ?= $(ROOT)/plots

# How many version-chains to sample (each fans out to all of its versions;
# N_PAPERS x len(prompts/catalog.yaml) agent runs is the eval workload).
N_PAPERS   ?= 200

# The arXiv snapshot (one paper record per line; the source for sampling)
SNAPSHOT ?= $(DATA)/catalog/arxiv-metadata-oai-snapshot.json
# the SCImago CSV, relative to data/catalog/ (drop the export there)
SCIMAGO  ?= scimagojr 2025.csv
JOURNALS ?= $(DATA)/catalog/scimago-journals.jsonl
# the Elsevier CiteScore xlsx export, relative to data/catalog/
CITESCORE     ?= 1000-source-results.xlsx
CITESCORE_OUT ?= $(DATA)/catalog/citescore-journals.jsonl

.PHONY: help sample scimago citescore expand annotate download extract eval \
        embed compare prep run plots install \
        format format-check test coverage checks clean

help:
	@echo "Data pipeline (top to bottom; each stage's output is the next's input)"
	@echo ""
	@echo "  1. make sample      pick $(N_PAPERS) version-chains from the arXiv snapshot"
	@echo "                       (N_PAPERS=...; SAMPLE_ARGS for seed/window)"
	@echo "                       -> data/catalog/chains.jsonl"
	@echo "  2. make scimago     tidy the SCImago CSV -> data/catalog/scimago-journals.jsonl"
	@echo "  3. make citescore   tidy the Elsevier CiteScore xlsx -> data/catalog/citescore-journals.jsonl"
	@echo "  4. make expand      one row per version (paper_id + chain metadata)"
	@echo "                       -> data/catalog/versions.jsonl"
	@echo "  5. make annotate    S2-enrich (citations) + SCImago & CiteScore venue join"
	@echo "                       + normalize -> data/catalog/papers-annotated.jsonl"
	@echo "  6. make download    fetch the PDFs (needs CONTACT=you@example.com)"
	@echo "                       -> data/pdfs/  + data/catalog/versions-with-paths.jsonl"
	@echo "  7. make extract     pdfs -> plain text -> data/text/"
	@echo ""
	@echo "Compute pipeline"
	@echo "  8. make eval        the agent critiques -> data/feedback/ (evaluations.jsonl + .md)"
	@echo "  9. make embed       embed each unit     -> data/embeddings/"
	@echo " 10. make compare     the overlap report  -> data/results/"
	@echo ""
	@echo "  make prep           sample -> scimago -> citescore -> expand -> annotate -> download -> extract"
	@echo "  make run            prep -> eval -> embed -> compare        (the whole thing)"
	@echo "  make plots          plotting (R) — not wired yet; data is ready"
	@echo ""
	@echo "Setup & developer checks"
	@echo "  make install        install the package + dev tools (editable)"
	@echo "  make format         black-format the package and tests"
	@echo "  make format-check   black --check; fails if unformatted"
	@echo "  make test           the pytest suite (with coverage)"
	@echo "  make coverage       tests + coverage + htmlcov/ report"
	@echo "  make checks         format-check + test"
	@echo "  make clean          remove build/bytecode/coverage artifacts"
	@echo ""
	@echo "Overrides: DATA, PLOTS, N_PAPERS; per-stage args via *_ARGS, e.g."
	@echo "  make sample SAMPLE_ARGS=\"--seed 1 --ceiling-date 2026-11-25\""

install:
	cd $(ROOT) && $(PY) -m pip install -e "$(PKG)[dev]"

# =========================================================================
# Data pipeline (sample -> scimago -> annotate -> expand -> download)
# =========================================================================

# 1. Sample N version-chains from the raw snapshot. Streaming (reservoir
#    sample) so the multi-GB input never loads whole. Reproducible given
#    the same seed + window.
sample:
	$(PY) $(ROOT)/scripts/sample-chains.py $(SNAPSHOT) \
		$(DATA)/catalog/chains.jsonl $(N_PAPERS) \
		$(SAMPLE_ARGS)
	@echo "==> sampled chains -> $(DATA)/catalog/chains.jsonl"

# 2. Tidy the SCImago CSV (the user drops the export into data/catalog/).
scimago:
	@[ -f "$(DATA)/catalog/$(SCIMAGO)" ] || { \
		echo "missing: $(DATA)/catalog/$(SCIMAGO)"; \
		echo "  download the SCImago export and save it as '$(SCIMAGO)'"; \
		exit 1; }
	$(PY) $(ROOT)/scripts/tidy-scimago.py \
		"$(DATA)/catalog/$(SCIMAGO)" $(JOURNALS)
	@echo "==> journals -> $(JOURNALS)"

# 3. Tidy the Elsevier CiteScore xlsx export (the user drops it into
#    data/catalog/). A second venue table, independent of SCImago; the two
#    meet at the annotate join on the same venue key.
citescore:
	@[ -f "$(DATA)/catalog/$(CITESCORE)" ] || { \
		echo "missing: $(DATA)/catalog/$(CITESCORE)"; \
		echo "  download the Elsevier CiteScore source export and save it as '$(CITESCORE)'"; \
		exit 1; }
	$(PY) $(ROOT)/scripts/tidy-citescore.py \
		"$(DATA)/catalog/$(CITESCORE)" $(CITESCORE_OUT)
	@echo "==> citescore -> $(CITESCORE_OUT)"

# 4. Expand each chain to one row per version — the unit of eval/download.
#    Each row gets paper_id (file stem) and the chain metadata (chain,
#    version, version_position, n_versions) that ride through as metadata.
expand:
	$(PY) $(ROOT)/scripts/expand-versions.py \
		$(DATA)/catalog/chains.jsonl \
		$(DATA)/catalog/versions.jsonl
	@echo "==> version rows -> $(DATA)/catalog/versions.jsonl"

# 5. Annotate: the S2 lookup (citations = the human-side impact) + the
#    SCImago journal join (venue metrics) + the CiteScore venue join +
#    normalize to the study's columns. Joins onto the per-version rows so
#    the eval stage finds a row keyed by each paper_id/file stem.
annotate:
	cd $(ROOT)/$(PKG) && $(PY) -m feedback_evaluator annotate \
		--papers $(DATA)/catalog/versions.jsonl \
		--journals $(JOURNALS) \
		--citescore $(CITESCORE_OUT) \
		--out $(DATA)/catalog/papers-annotated.jsonl \
		$(ANNOTATE_ARGS)
	@echo "==> annotated catalog -> $(DATA)/catalog/papers-annotated.jsonl"

# 6. Fetch the PDFs, one per (chain, version). Needs a CONTACT email (arXiv
#    asks for one in the User-Agent). Resumable; existing valid PDFs are
#    skipped. Writes the paths back so the eval stage's join file has them.
download:
	@[ -n "$(CONTACT)" ] || { echo "set CONTACT=you@example.com (arXiv UA)"; exit 1; }
	mkdir -p $(DATA)/pdfs
	$(PY) $(ROOT)/scripts/fetch-pdfs.py \
		$(DATA)/catalog/papers-annotated.jsonl \
		$(DATA)/catalog/versions-with-paths.jsonl \
		$(DATA)/pdfs
	@echo "==> pdfs -> $(DATA)/pdfs"

# 7. Text extraction (the agent reads text, not raw PDF, when it exists).
extract:
	mkdir -p $(DATA)/text
	cd $(ROOT)/$(PKG) && $(PY) -m feedback_evaluator extract \
		--papers-dir $(DATA)/pdfs --text-dir $(DATA)/text

# =========================================================================
# Compute pipeline (eval -> embed -> compare)
# =========================================================================

# 8. The agent critiques every (paper, prompt). --annotated is the join
#    source for doi/citations/journal/citescore. --resume skips pairs done.
eval:
	mkdir -p $(DATA)/feedback
	cd $(ROOT)/$(PKG) && $(PY) -m feedback_evaluator eval \
		--papers-dir $(DATA)/pdfs \
		--system $(PROMPTS)/system.md \
		--catalog $(PROMPTS)/catalog.yaml \
		--annotated $(DATA)/catalog/versions-with-paths.jsonl \
		--text-dir $(DATA)/text \
		--feedback-dir $(DATA)/feedback \
		--model partner --resume \
		$(EVAL_ARGS)
	@echo "==> feedback -> $(DATA)/feedback"

# 9. Embed each unit. Server via EMBED_URL / EMBED_API_KEY / EMBED_MODEL.
embed:
	cd $(ROOT)/$(PKG) && $(PY) -m feedback_evaluator embed \
		--feedback-dir $(DATA)/feedback \
		--out-dir $(DATA)/embeddings \
		$(EMBED_ARGS)
	@echo "==> embeddings -> $(DATA)/embeddings"

# 10. The overlap report.
compare:
	cd $(ROOT)/$(PKG) && $(PY) -m feedback_evaluator compare \
		--embeddings-file $(DATA)/embeddings/embeddings.jsonl \
		--out-dir $(DATA)/results \
		$(COMPARE_ARGS)
	@echo "==> report -> $(DATA)/results/overlap_report.json"

# =========================================================================
# Whole pipeline
# =========================================================================

prep: sample scimago citescore expand annotate download extract
	@echo "==> prep done"

run: prep eval embed compare
	@echo "==> run done"

# Plotting: R (not wired). The report + embeddings are ready and have been
# checked column-by-column against the 11 scripts in original_version/scripts/
# — those R scripts are what the plot round is (see TODO.md §3 for the mapping
# and the one merged-catalog caveat for plot-citations.r).
plots:
	@echo "plots are R; data is ready and verified against original_version/scripts/:"
	@echo "  report:   $(DATA)/results/overlap_report.json"
	@echo "  embeds:   $(DATA)/embeddings/embeddings.jsonl"
	@echo "  (R round: $(ROOT)/original_version/scripts/*.r — see TODO.md section 3)"

# =========================================================================
# Developer checks
# =========================================================================

format:
	cd $(ROOT)/$(PKG) && black feedback_evaluator tests

format-check:
	cd $(ROOT)/$(PKG) && black --check feedback_evaluator tests

test:
	cd $(ROOT)/$(PKG) && $(PY) -m pytest -q

coverage:
	cd $(ROOT)/$(PKG) && $(PY) -m pytest -q \
		--cov-report=term-missing --cov-report=html:htmlcov
	@echo "html report: $(ROOT)/$(PKG)/htmlcov/index.html"

checks: format-check test

clean:
	cd $(ROOT) \
		&& rm -rf build dist .pytest_cache \
			$(PKG)/.pytest_cache .coverage $(PKG)/.coverage $(PKG)/htmlcov
	find $(ROOT) -type d -name '__pycache__' -not -path '$(ROOT)/.git/*' -exec rm -rf {} +
