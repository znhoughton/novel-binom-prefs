## pilot_tok_lmer.R -----------------------------------------------------------
##
## Cheap look at whether a token-count constraint does anything, before
## committing to 20 Bayesian refits at roughly 2.5 hours each.
##
## Tok is the token analogue of Len:
##
##     Tok = n_tokens(word2) - n_tokens(word1)
##     Len = n_syllables(word2) - n_syllables(word1)
##
## and unlike every other constraint it is model-specific, because each model
## tokenizes with its own vocabulary. Scripts/compute_token_counts.py writes the
## counts; there are only four distinct tokenizers across the 20 models, so Tok
## takes only four distinct values over the item set.
##
## The question is whether the models' consistent sensitivity to Len survives
## putting Tok in the same model, or whether Len has been standing in for
## tokenization all along. Over the 444 items the two correlate at only
## r = 0.26-0.31 depending on the tokenizer, so there is room for both.
##
## This is a frequentist stand-in, not the analysis: random intercepts for
## prompt and item rather than the by-prompt slopes over every constraint that
## the brms fits use. It is for the direction and rough size of Tok, and for
## whether Len moves when Tok is added. Read the sign and the t, not the p.

suppressPackageStartupMessages({
  library(tidyverse)
  library(lme4)
})

options(contrasts = c("contr.sum", "contr.sum"))
set.seed(964)

source("load_llm_data.R")

TOKENS <- "../Data/token_counts.csv"
OUT    <- "../Results/pilot_tok_lmer.csv"

llm <- load_llm_data("../Data/llm-prefs")
scores <- llm$scores

tok <- read_csv(TOKENS, show_col_types = FALSE, progress = FALSE) %>%
  select(model, item_id, Tok)

## Tok joins on (model, item_id), not item_id alone: that is what makes it
## model-specific. An inner join would silently drop a model whose tokenizer
## failed to download, so check the coverage instead.
scores <- scores %>%
  mutate(model_chr = as.character(model)) %>%
  left_join(tok, by = c("model_chr" = "model", "item_id" = "item_id"))

missing <- scores %>% filter(is.na(Tok)) %>% distinct(model_chr) %>% pull()
if (length(missing)) {
  stop(length(missing), " model(s) have no token counts, first: ", missing[[1]],
       ". Run Scripts/compute_token_counts.py.")
}

TERMS <- c(CONSTRAINTS_MODELLED, "Tok", "bigram_logodds_z")
f <- as.formula(paste("preference ~", paste(TERMS, collapse = " + "),
                      "+ (1 | prompt_value) + (1 | Item)"))
message("formula: ", deparse1(f))

## Len with and without Tok in the model, so the comparison is like for like.
f_noTok <- as.formula(paste("preference ~",
                            paste(setdiff(TERMS, "Tok"), collapse = " + "),
                            "+ (1 | prompt_value) + (1 | Item)"))

model_names <- levels(droplevels(factor(scores$model)))
message(length(model_names), " model(s)\n")

res <- map_dfr(model_names, function(m) {
  d <- scores %>% filter(model_chr == m)
  nm <- str_remove(m, "^.*/")

  fit  <- lmer(f, data = d, REML = FALSE,
               control = lmerControl(calc.derivs = FALSE))
  fit0 <- lmer(f_noTok, data = d, REML = FALSE,
               control = lmerControl(calc.derivs = FALSE))

  co  <- summary(fit)$coefficients
  co0 <- summary(fit0)$coefficients

  out <- tibble(
    model = nm,
    family = d$model_family[[1]],
    params = d$params[[1]],
    tok_est = co["Tok", "Estimate"],
    tok_t   = co["Tok", "t value"],
    len_est = co["Len", "Estimate"],
    len_t   = co["Len", "t value"],
    len_est_noTok = co0["Len", "Estimate"],
    len_t_noTok   = co0["Len", "t value"],
    ## How much of Len's coefficient the token term absorbs.
    len_shrink = 1 - co["Len", "Estimate"] / co0["Len", "Estimate"]
  )
  message(sprintf("  %-32s Tok %+6.3f (t %+6.2f)   Len %+6.3f -> %+6.3f (%+4.0f%%)",
                  nm, out$tok_est, out$tok_t, out$len_est_noTok, out$len_est,
                  100 * out$len_shrink))
  out
})

write_csv(res, OUT)

cat("\n==================== pilot summary ====================\n")
res %>%
  arrange(family, params) %>%
  transmute(model, family,
            Tok = sprintf("%+.3f", tok_est), t_Tok = sprintf("%+.2f", tok_t),
            Len_alone = sprintf("%+.3f", len_est_noTok),
            Len_withTok = sprintf("%+.3f", len_est),
            t_Len = sprintf("%+.2f", len_t)) %>%
  as.data.frame() %>%
  print(row.names = FALSE)

cat("\n")
cat(sprintf("Tok: positive in %d of %d, |t| > 2 in %d\n",
            sum(res$tok_est > 0), nrow(res), sum(abs(res$tok_t) > 2)))
cat(sprintf("Len: positive in %d of %d, |t| > 2 in %d (with Tok in the model)\n",
            sum(res$len_est > 0), nrow(res), sum(abs(res$len_t) > 2)))
cat(sprintf("Len coefficient change when Tok is added: median %+.1f%%, range %+.1f%% to %+.1f%%\n",
            100 * median(res$len_shrink),
            100 * min(res$len_shrink), 100 * max(res$len_shrink)))
message("\nwrote ", OUT)
