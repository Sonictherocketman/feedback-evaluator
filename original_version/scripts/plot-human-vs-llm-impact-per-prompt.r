#!/usr/bin/env Rscript
# Human impact (citations) vs LLM impact, one point per (paper, prompt)
# — the *raw*, unaveraged version of
# plot-human-vs-llm-impact-by-paper.r. x is the per-prompt llm_impact
# from the compare report's `units` section; the paper's citation count
# comes from `papers` (one row per paper, joined on `paper`). Points
# cluster in vertical stacks of the paper's prompts (same citations,
# varying score).
# Usage: Rscript plot-human-vs-llm-impact-per-prompt.r overlap_report.json [out.png]
# Needs only the common trio: jsonlite, dplyr, ggplot2

library(jsonlite)
library(dplyr)
library(ggplot2)

args    <- commandArgs(trailingOnly = TRUE)
path    <- if (length(args) >= 1) args[1] else "data/results/overlap_report.json"
out_png <- if (length(args) >= 2) args[2] else "human_vs_llm_impact_per_prompt.png"

rep <- fromJSON(path, simplifyVector = TRUE)
per <- rep$papers$values   # section is wrapped as {meta, values}
if (!is.data.frame(per)) {
  # mixed keys per paper (single-unit papers lack the intra_paper_*
  # stats, some papers have null citations/impact), so jsonlite keeps
  # papers as a list of rows. Per row, null fields come back length-0
  # and break as.data.frame, so coerce them to NA; then bind_rows unions
  # the columns. `paper` is already a real column of each row.
  per <- dplyr::bind_rows(lapply(per, function(x) {
    x <- lapply(x, function(v) if (length(v) == 0) NA else v)
    as.data.frame(x, stringsAsFactors = FALSE)
  }))
}
df   <- rep$units$values %>%
  as.data.frame() %>%
  left_join(per %>% select(paper, citations), by = "paper") %>%
  filter(!is.na(llm_impact), !is.na(citations))

n_all <- nrow(rep$units$values)
message(sprintf("plotting %d of %d units (dropped %d with missing score or citations)",
                nrow(df), n_all, n_all - nrow(df)))

p <- ggplot(df, aes(llm_impact, citations + 1)) +
  geom_point(alpha = 0.6, size = 1.6, colour = "darkgreen") +
  scale_x_continuous(limits = c(0, max(df$llm_impact, na.rm = TRUE))) +
  # citations are heavy-tailed and can hit 0: log10 scale on the raw +1,
  # ticks read 1, 10, 100... and the axis starts at 1 (0 citations)
  scale_y_log10(limits = c(1, max(df$citations, na.rm = TRUE) + 1)) +
  labs(
    x    = "LLM impact (per-prompt llm_impact)",
    y    = "human impact + 1 (citations, log scale)",
    title = "Human impact (citations) vs LLM impact, per prompt",
    subtitle = "One point per (paper, prompt); citations are per-paper"
  ) +
  theme_minimal() +
  theme(
    plot.background  = element_rect(fill = "white", colour = NA),
    panel.background = element_rect(fill = "white", colour = NA)
  )

ggsave(out_png, p, width = 8, height = 5, dpi = 150, bg = "white")
print(p)
unlink("Rplots.pdf")   # print() opens a pdf device in the CWD; drop it
