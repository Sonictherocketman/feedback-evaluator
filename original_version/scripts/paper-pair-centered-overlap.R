# Shared helper for the *-vs-overlap plots: mean overlap per *pair of
# papers*, computed from the raw embeddings with each vector mean-centered
# (per-feature grand mean removed) before L2 normalization. Centering
# drops the common direction all text embeddings share, so the overlaps
# are more discriminative than the raw-cosine mean_cosine in the report.
# Needs only jsonlite.

# --- load ---
# embeddings.jsonl is JSON *lines*; parse each line (one object, so the
# single-document parser is happy) and pull out just the fields needed.
# (a full-frame rbind on fromJSON results mangles column structure on
# single-row frames, so we keep the list-of-vectors approach)
centered_paper_overlaps <- function(emb_path) {
  recs  <- lapply(readLines(emb_path, warn = FALSE),
                  function(l) fromJSON(l, simplifyVector = TRUE))
  # each record is a flat object; r$paper is a scalar string,
  # vapply pre-allocates a character(1) output so we get a clean vector
  paper <- vapply(recs, function(r) r$paper, character(1))
  # stack the embedding vectors into a numeric matrix: rows = units,
  # columns = embedding dimensions
  V     <- do.call(rbind, lapply(recs, function(r) r$vector))

  # --- center + normalize ---
  # mean-center each embedding dimension (subtract the per-feature mean),
  # then L2-normalize each row.  t(t(V) - colMeans(V)) broadcasts the
  # one-dimensional colMeans across every row without making a full n*m
  # copy — much lighter on memory for a large embedding matrix.
  # The row dot product after L2-normalization is a genuine cosine in
  # [-1, 1] on the centered vectors.
  # pmax(nn, 1e-12) guards against zero-length vectors (division by zero).
  C  <- t(t(V) - colMeans(V))
  nn <- sqrt(rowSums(C^2))
  S  <- tcrossprod(C / pmax(nn, 1e-12))  # n x n cosine matrix

  # --- per-pair mean overlap ---
  # split the row indices by paper name so we know which rows belong to
  # which paper.  combn(papers, 2) produces a 2-row matrix where each
  # column is a (paper_a, paper_b) pair.
  unit_idx <- split(seq_len(nrow(V)), paper)
  papers   <- names(unit_idx)
  pairs    <- combn(papers, 2)   # 2 x (n choose 2) matrix
  # for each pair, compute the mean cosine between ALL unit vectors in
  # paper_a and ALL unit vectors in paper_b — this is the "overlap"
  # between the two papers.
  means    <- apply(pairs, 2, function(p) {
    ia <- as.integer(unit_idx[[p[1]]])   # row indices for paper_a
    ib <- as.integer(unit_idx[[p[2]]])   # row indices for paper_b
    mean(S[ia, ib])                       # mean of all pairwise cosines
  })

  data.frame(
    paper_a      = pairs[1, ],
    paper_b      = pairs[2, ],
    mean_overlap = means,
    stringsAsFactors = FALSE
  )
}
