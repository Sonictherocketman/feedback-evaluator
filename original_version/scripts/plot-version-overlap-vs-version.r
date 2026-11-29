#!/usr/bin/env Rscript
# Version-chain overlap as a function of version number, one crude first
# look at whether later revisions drift toward or away from earlier
# ones. Uses the compare report's `paper_pairs` section, restricted to
# pairs that are versions of the SAME base paper (same_chain == TRUE):
# a version number only has meaning within a chain, so the cross-chain
# pairs (different papers, unrelated version counts) are dropped.
#
# x = the pair's LATER version number (max of the two papers' vN), i.e. how
#     far out from v1 the comparison reaches;  v1-vs-v2 pairs land at x=2.
# y = the pair's mean_cosine (raw, from the report).
# group / colour = the chain (base arXiv id). A linear regression line is
#     drawn per chain (only for chains with >= 2 such pairs; most chains
#     are v1/v2 only -> a single point, no line).
#
# Crude on purpose: see if there's any overall pattern before digging in.
# Usage: Rscript plot-version-overlap-vs-version.r overlap_report.json [out.png]
# Needs only the common trio: jsonlite, dplyr, ggplot2

library(jsonlite)
library(dplyr)
library(ggplot2)

args    <- commandArgs(trailingOnly = TRUE)
path    <- if (length(args) >= 1) args[1] else "data/versions/results/overlap_report.json"
out_png <- if (length(args) >= 2) args[2] else "versions_overlap_vs_version.png"

rep <- fromJSON(path, simplifyVector = TRUE)
pp  <- rep$paper_pairs$values   # section is wrapped as {meta, values}

# --- extract version number ---
# trailing version number of an arXiv id (v1 -> 1, v23 -> 23, none -> NA)
ver_n <- function(p) {
  m <- regmatches(p, regexpr("v[0-9]+$", p))
  vapply(m, function(s) suppressWarnings(as.numeric(sub("^v", "", s))), numeric(1))
}

# --- build per-pair data frame ---
# same_chain == TRUE filters to pairs that are versions of the SAME paper;
# cross-chain pairs (different papers, unrelated version counts) carry no
# meaning for a version-axis plot.
# pmax(v_a, v_b) gives the later version — this is how far the pair's
# comparison reaches from v1.  v1-vs-v2 pairs land at x=2.
df <- pp %>%
  filter(same_chain == TRUE, !is.na(chain)) %>%
  mutate(
    v_a = ver_n(paper_a),
    v_b = ver_n(paper_b),
    version = pmax(v_a, v_b)   # the later version reaches how far out
  ) %>%
  filter(!is.na(version)) %>%
  transmute(chain, version, overlap = mean_cosine)

# --- chain summary ---
# count chains and label which ones have >= 2 pairs (enough for a trend
# line).  This count feeds the message() and the plot subtitle.
tab <- df %>% count(chain, name = "n_pairs") %>%
  mutate(label = ifelse(n_pairs >= 2, "trend", "single v1v2"))

n_chains <- nrow(tab)
n_trend  <- sum(tab$label == "trend")
message(sprintf(
  "plotting %d within-chain pairs across %d chains (%d with >= 2 pairs, so a trend line)",
  nrow(df), n_chains, n_trend
))

# distinct integer version range for a clean 1..max axis
xlmts <- c(1, max(df$version, na.rm = TRUE) + 1)
ylmts <- range(df$overlap, na.rm = TRUE)
ylmts <- c(ylmts[1] - 0.01, ylmts[2] + 0.01)

# --- plot ---
p <- ggplot(df, aes(version, overlap, colour = chain)) +
  geom_point(size = 2.6, alpha = 0.85) +
  # one line per chain; chains with a single point emit a warning and are
  # skipped, not an error. se=FALSE so a 2-point chain still shows its line.
  geom_smooth(method = "lm", se = FALSE, linewidth = 0.9) +
  scale_x_continuous(
    limits = xlmts,
    breaks = seq(1, floor(max(df$version, na.rm = TRUE)), 1),
    labels = function(v) paste0("v", v)
  ) +
  labs(
    x      = "later version number of the pair (v1-v2 -> 2, v1-v5 -> 5, ...)",
    y      = "mean overlap (cosine) between the two versions",
    colour = "chain (base arXiv id)",
    title  = "Version-chain overlap vs version number (crude first look)",
    subtitle = paste0(
      "Within-chain paper pairs only (versions of the same paper); ",
      nrow(df), " pairs, ", n_chains, " chains, ", n_trend, " with a trend line"
    )
  ) +
  theme_minimal() +
  theme(
    plot.background  = element_rect(fill = "white", colour = NA),
    panel.background = element_rect(fill = "white", colour = NA)
  )

ggsave(out_png, p, width = 8, height = 5, dpi = 150, bg = "white")
print(p)
unlink("Rplots.pdf")   # print() opens a pdf device in the CWD; drop it
