## fit_constraints_tok.R ------------------------------------------------------
##
## The bigram-controlled constraint model with a token-count term added, one fit
## per language model.
##
##     Tok = n_tokens(word2) - n_tokens(word1)
##
## the token analogue of Len = n_syllables(word2) - n_syllables(word1). Unlike
## every other constraint, Tok is model-specific: each model tokenizes with its
## own vocabulary, so the predictor differs across fits even though the item set
## does not. That is the point of the term. The models track Len consistently
## even though a language model sees tokens rather than syllables, and the
## obvious deflationary reading is that Len has been standing in for
## tokenization. Over the 444 items the two correlate at only r = 0.26-0.31
## depending on the tokenizer, and a pilot lmer (pilot_tok_lmer.R) leaves Len
## positive in all 20 models with Tok in the model, so there is room for both.
##
## This is the bigram-controlled arm specifically, because that is the arm the
## paper reports: the per-constraint figure and every per-constraint count in
## the text come from `constraints_bg`, not from the uncontrolled fits.
##
## Specification is exactly the existing bigram-controlled arm in
## llm_prefs_analysis.Rmd with Tok appended, including the by-prompt random
## slopes over every term, so the Tok estimate is comparable with the other
## constraints rather than being privileged or handicapped by a different
## random-effects structure.
##
## Needs Data/token_counts.csv (Scripts/compute_token_counts.py).
## Writes models/llm_constraints_bgtok_*.rds and Results/constraints_bgtok.csv.
##
## This is a long job: the arm it extends takes about 2.5 hours per model, and
## adding a term widens the by-prompt covariance matrix from 10x10 to 11x11.
## Budget on the order of two days for all 20. Fits are cached by `file=`, so an
## interrupted run resumes rather than restarting.

suppressPackageStartupMessages({
  library(tidyverse)
  library(brms)
  library(posterior)
})

options(contrasts = c("contr.sum", "contr.sum"))

source("load_llm_data.R")

MODELS_DIR <- "models"
DATA_DIR   <- "../Data/llm-prefs"
TOKENS     <- "../Data/token_counts.csv"
OUT_DIR    <- "../Results"
PREFIX     <- "llm_constraints_bgtok_"

SEED   <- 964
ITER   <- 4000
WARMUP <- 2000
CHAINS <- 4
CORES  <- 4

set.seed(SEED)
dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)
dir.create(MODELS_DIR, showWarnings = FALSE, recursive = TRUE)

## ---- data ------------------------------------------------------------------
llm <- load_llm_data(DATA_DIR)
scores <- llm$scores %>% mutate(model_chr = as.character(model))

tok <- read_csv(TOKENS, show_col_types = FALSE, progress = FALSE) %>%
  select(model, item_id, Tok)

## Joins on (model, item_id): this is the one predictor that is not a property
## of the item alone. A left join plus an explicit check, rather than an inner
## join, so a model whose counts are missing fails loudly instead of vanishing.
scores <- scores %>%
  left_join(tok, by = c("model_chr" = "model", "item_id" = "item_id"))

gap <- scores %>% filter(is.na(Tok)) %>% distinct(model_chr) %>% pull()
if (length(gap)) {
  stop(length(gap), " model(s) have no token counts, first: ", gap[[1]],
       ". Run Scripts/compute_token_counts.py first.")
}

## Tok is a signed count difference, like Len and Lapse, so it stays on its raw
## scale: zero means the two nouns take equally many tokens, which is the
## interpretable origin. Centring would move that onto this item set's mean.
TERMS <- c(CONSTRAINTS_MODELLED, "Tok", "bigram_logodds_z")

message("terms: ", paste(TERMS, collapse = " + "))
message("Tok SD within model: ",
        paste(sprintf("%.2f", range(
          scores %>% group_by(model_chr) %>% summarise(s = sd(Tok)) %>% pull(s))),
          collapse = " to "))

f <- as.formula(paste(
  "preference ~", paste(TERMS, collapse = " + "),
  "+ (", paste(TERMS, collapse = " + "), "| prompt_value) + (1 | Item)"))
message("\nformula: ", deparse1(f), "\n")

## ---- fit -------------------------------------------------------------------
model_names <- levels(droplevels(factor(scores$model)))
message(length(model_names), " model(s) to fit\n")

rows <- map_dfr(seq_along(model_names), function(i) {
  m  <- model_names[[i]]
  nm <- str_remove(m, "^.*/")
  d  <- scores %>% filter(model_chr == m)

  stem <- file.path(MODELS_DIR, paste0(PREFIX, make.names(m)))
  cached <- file.exists(paste0(stem, ".rds"))
  message(sprintf("[%d/%d] %-34s %s", i, length(model_names), nm,
                  if (cached) "(cached)" else "fitting..."))

  t0 <- Sys.time()
  fit <- brm(
    f, data = d, family = gaussian(),
    iter = ITER, warmup = WARMUP, chains = CHAINS, cores = CORES, seed = SEED,
    file = stem, refresh = 0
  )
  el <- as.numeric(difftime(Sys.time(), t0, units = "mins"))

  dr <- as_draws_df(fit) %>% as_tibble()
  s  <- summarise_draws(dr)
  s  <- s[!is.na(s$rhat), ]

  out <- dr %>%
    select(any_of(paste0("b_", TERMS))) %>%
    pivot_longer(everything(), names_to = "term", values_to = "v") %>%
    group_by(term) %>%
    summarise(est  = median(v),
              lo   = quantile(v, .025),
              hi   = quantile(v, .975),
              pgt0 = 100 * mean(v > 0),
              .groups = "drop") %>%
    mutate(term = str_remove(term, "^b_"),
           model = m, name = nm,
           model_family = d$model_family[[1]],
           params = d$params[[1]],
           max_rhat = max(s$rhat),
           .before = 1)

  tk <- out %>% filter(term == "Tok")
  ln <- out %>% filter(term == "Len")
  message(sprintf("      Tok %+.3f [%+.3f, %+.3f] P%5.1f | Len %+.3f P%5.1f | rhat %.3f%s",
                  tk$est, tk$lo, tk$hi, tk$pgt0, ln$est, ln$pgt0,
                  out$max_rhat[[1]],
                  if (cached) "" else sprintf("  %.0f min", el)))

  rm(fit, dr); gc(verbose = FALSE)
  out
})

write_csv(rows, file.path(OUT_DIR, "constraints_bgtok.csv"))
message("\nwrote constraints_bgtok.csv: ", n_distinct(rows$model), " model(s), ",
        n_distinct(rows$term), " term(s)")

## ---- summary ---------------------------------------------------------------
cat("\n==================== Tok and Len, per model ====================\n")
rows %>%
  filter(term %in% c("Tok", "Len")) %>%
  select(name, model_family, params, term, est, lo, hi, pgt0) %>%
  pivot_wider(names_from = term, values_from = c(est, lo, hi, pgt0)) %>%
  arrange(model_family, params) %>%
  transmute(model = name, family = model_family,
            Tok = sprintf("%+.3f [%+.3f,%+.3f]", est_Tok, lo_Tok, hi_Tok),
            `P(Tok>0)` = sprintf("%.1f", pgt0_Tok),
            Len = sprintf("%+.3f [%+.3f,%+.3f]", est_Len, lo_Len, hi_Len),
            `P(Len>0)` = sprintf("%.1f", pgt0_Len)) %>%
  as.data.frame() %>%
  print(row.names = FALSE)

tk <- rows %>% filter(term == "Tok")
ln <- rows %>% filter(term == "Len")
cat(sprintf("\nTok: >=90%% above zero in %d of %d, >=90%% below in %d\n",
            sum(tk$pgt0 >= 90), nrow(tk), sum(tk$pgt0 <= 10)))
cat(sprintf("Len: >=90%% above zero in %d of %d\n",
            sum(ln$pgt0 >= 90), nrow(ln)))

bad <- rows %>% distinct(name, max_rhat) %>% filter(max_rhat > 1.05)
if (nrow(bad)) {
  warning(nrow(bad), " fit(s) with Rhat > 1.05: ",
          paste(bad$name, collapse = ", "))
} else {
  message("all fits converge (Rhat <= 1.05)")
}
