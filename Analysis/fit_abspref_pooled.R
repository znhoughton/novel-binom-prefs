## fit_abspref_pooled.R --------------------------------------------------------
##
## One bigram-controlled abstract-preference model over all 20 language models,
## with model as a random effect (Emily's comment on the Dec 2026 draft). The
## per-model fits in llm_prefs_analysis.Rmd answer "does this model show the
## effect?"; this answers "do language models, treated as a sample, show it?",
## so the population-level AbsPref interval carries the between-model spread.
##
##   pref  ~ AbsPref_c + bigram_logodds_z
##         + (AbsPref_c + bigram_logodds_z | model)
##         + (1 | Item)
##   sigma ~ (1 | model)
##
## - Fit to item means: `pref` is each model's preference for an item averaged
##   over the 51 prompts (20 x 444 = 8,880 rows). The full-data version (prompt
##   and model:prompt random effects, ~453k rows) was not tractable. Every item
##   appears in every prompt for every model, so averaging does not bias the
##   AbsPref estimate; it conditions the inference on these 51 prompts. The
##   per-model analyses keep prompt-level random effects.
## - Items: shared intercept across models. With one row per model x item, the
##   model-specific item deviation is the residual. Item-level predictors cannot
##   vary within item, so no item slopes.
## - exponential(1) priors on the model-level SDs (20 groups).
## - sigma varies by model: larger models give far more extreme log-odds, and a
##   single residual SD would let them dominate.
## - Bigram slope varies by model because the bigram corpus is matched per
##   family (constraints.R: bigram_corpus_for()).
##
## Mean raw `preference` (log-odds of the alphabetical order) as the DV, so the
## population AbsPref coefficient is in the same units as the per-model ones.
##
## Writes models/llm_abspref_bg_pooled_itemmeans.rds and Results/abspref_pooled_itemmeans.csv.
## Cached by `file=`, so rerunning after it finishes only re-summarises.

suppressPackageStartupMessages({
  library(tidyverse)
  library(brms)
  library(posterior)
})

options(contrasts = c("contr.sum", "contr.sum"))

source("load_llm_data.R")

MODELS_DIR <- "models"
DATA_DIR   <- "../Data/llm-prefs"
OUT_DIR    <- "../Results"
STEM       <- file.path(MODELS_DIR, "llm_abspref_bg_pooled_itemmeans")

SEED    <- 964
ITER    <- 4000
WARMUP  <- 2000
CHAINS  <- 4

set.seed(SEED)

## ---- data ------------------------------------------------------------------
llm    <- load_llm_data(DATA_DIR)
scores <- llm$scores %>%
  mutate(model = droplevels(factor(model)),
         prompt_value = factor(prompt_value),
         Item = factor(Item))

## Predictors are constant within model x item (bigram is matched per model's
## corpus, so it can differ across models for the same item).
chk <- scores %>% group_by(model, Item) %>%
  summarise(n = n(), a = n_distinct(AbsPref_c), b = n_distinct(bigram_logodds_z),
            .groups = "drop")
stopifnot(all(chk$a == 1), all(chk$b == 1), n_distinct(chk$n) == 1)

im <- scores %>%
  group_by(model, Item) %>%
  summarise(pref = mean(preference), AbsPref_c = first(AbsPref_c),
            bigram_logodds_z = first(bigram_logodds_z), .groups = "drop")

message(sprintf("item-mean rows: %d | models: %d | items: %d | prompts averaged: %d",
                nrow(im), nlevels(im$model), nlevels(im$Item), chk$n[1]))
stopifnot(!anyNA(im$pref), !anyNA(im$AbsPref_c), !anyNA(im$bigram_logodds_z))

f <- bf(
  pref ~ AbsPref_c + bigram_logodds_z +
    (AbsPref_c + bigram_logodds_z | model) +
    (1 | Item),
  sigma ~ (1 | model)
)

priors <- c(
  prior(exponential(1), class = sd, group = model),
  prior(exponential(1), class = sd, group = model, dpar = sigma)
)

## ---- fit -------------------------------------------------------------------
t0 <- Sys.time()
message("start: ", format(t0))
fit <- brm(
  f, data = im, family = gaussian(), prior = priors,
  iter = ITER, warmup = WARMUP, chains = CHAINS, cores = CHAINS,
  backend = "cmdstanr",
  seed = SEED, file = STEM, refresh = 500
)
message(sprintf("elapsed: %.1f min",
                as.numeric(difftime(Sys.time(), t0, units = "mins"))))

## ---- summary ---------------------------------------------------------------
dr <- as_draws_df(fit)
s  <- summarise_draws(dr)
max_rhat <- max(s$rhat, na.rm = TRUE)

## Every population-level term and hyperparameter, for the appendix table.
keep <- c("b_Intercept", "b_AbsPref_c", "b_bigram_logodds_z", "b_sigma_Intercept",
          grep("^(sd|cor)_", names(dr), value = TRUE))
pop <- dr %>%
  as_tibble() %>%
  select(all_of(keep)) %>%
  pivot_longer(everything(), names_to = "term", values_to = "v") %>%
  group_by(term) %>%
  summarise(est = median(v), lo = quantile(v, .025), hi = quantile(v, .975),
            pgt0 = 100 * mean(v > 0), .groups = "drop") %>%
  left_join(s %>% select(term = variable, rhat, ess_bulk), by = "term") %>%
  mutate(term = factor(term, levels = keep)) %>%
  arrange(term) %>%
  mutate(term = as.character(term), max_rhat = max_rhat)

write_csv(pop, file.path(OUT_DIR, "abspref_pooled_itemmeans.csv"))

print(summary(fit))
cat("\n=========== population-level and between-model SDs ===========\n")
print(as.data.frame(pop), row.names = FALSE, digits = 3)
cat(sprintf("\nmax Rhat: %.3f | divergences: %d\n", max_rhat,
            sum(nuts_params(fit)$Value[nuts_params(fit)$Parameter == "divergent__"])))
