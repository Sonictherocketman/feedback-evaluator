# feedback_evaluator

Clean reimplementation of the paper-critique pipeline. The Makefile at
the repo root drives the bash stages (sample, download, annotate, plot);
this package is the four computational stages:

| stage     | command            | reads                                | writes                              |
|-----------|--------------------|---------------------------------------|-------------------------------------|
| annotate  | `annotate`        | `data/catalog/papers.jsonl`          | `data/catalog/papers-annotated.jsonl` |
| eval      | `eval`            | pdfs + prompts + annotated catalog   | `data/feedback/` (`.md` + jsonl)    |
| embed     | `embed`           | `data/feedback/evaluations.jsonl`    | `data/embeddings/` (jsonl + manifest) |
| compare   | `compare`         | `data/embeddings/embeddings.jsonl`   | `data/results/overlap_report.json`  |

`tests/test_schema.py` locks the exact field set of each stage's output
(the `evaluations.jsonl` record, the `embeddings.jsonl` row, and the
`overlap_report.json` sections) so a rename trips `make test`.

## Development

From the **repo root**:

```bash
make install     # pip install -e "feedback_evaluator[dev]"
make format      # black (79 col)
make test        # pytest + coverage
make coverage    # pytest + coverage + htmlcov/
make scan        # semgrep
make checks      # format-check + test + scan
```
