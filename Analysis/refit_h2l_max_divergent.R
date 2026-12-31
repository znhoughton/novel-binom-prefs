## refit_h2l_max_divergent.R ------------------------------------------------------
##
## Refits the maximal LLM -> human models that had divergent transitions in
## fit_human_maximal.R (pythia-410m: 3, OLMo-2-0425-1B: 1), with
## adapt_delta = 0.99 (smaller step size). Same data, formula, seed and
## iterations otherwise. Overwrites those models' .rds files and their rows in
## Results/llm_predicts_human_max.csv.

suppressPackageStartupMessages({
  library(tidyverse)
  library(brms)
  library(posterior)
})

options(contrasts = c("contr.sum", "contr.sum"))

source("load_llm_data.R")
source("load_human_data.R")

OUT_DIR    <- "../Results"
MODELS_DIR <- "models"
SEED <- 964; ITER <- 4000; WARMUP <- 2000; CHAINS <- 4; CORES <- 4
ADAPT_DELTA <- 0.99
set.seed(SEED)

REFIT <- c("EleutherAI/pythia-410m", "allenai/OLMo-2-0425-1B")

llm   <- load_llm_data("../Data/llm-prefs")
human <- load_human_data("../Data/human-responses", min_checks = 8)

llm_items <- llm$items %>%
  group_by(model) %>%
  mutate(llm_pref_z = preference / sd(preference)) %>%
  ungroup() %>%
  select(model, model_family, params, item_id, llm_pref_z)
h2l_trials <- human$trials %>% select(participant, item_id, Item, alpha_answer)

n_div <- function(fit) {
  np <- nuts_params(fit)
  sum(np$Value[np$Parameter == "divergent__"])
}

new_rows <- map_dfr(REFIT, function(m) {
  d <- h2l_trials %>% inner_join(llm_items %>% filter(model == m), by = "item_id")
  fit <- brm(
    alpha_answer ~ llm_pref_z + (llm_pref_z | participant) + (1 | Item),
    data = d, family = bernoulli(link = "logit"),
    iter = ITER, warmup = WARMUP, chains = CHAINS, cores = CORES, seed = SEED,
    control = list(adapt_delta = ADAPT_DELTA),
    backend = "cmdstanr", refresh = 0,
    file = file.path(MODELS_DIR, paste0("h2llm_max_", make.names(m))),
    file_refit = "always"
  )
  dr <- as_draws_df(fit)
  s  <- summary(fit)
  meta <- llm_items %>% filter(model == m) %>% slice(1)
  out <- tibble(
    model = m, model_family = meta$model_family, params = meta$params,
    n_trials = nobs(fit),
    est  = median(dr$b_llm_pref_z),
    lo   = s$fixed["llm_pref_z", "l-95% CI"],
    hi   = s$fixed["llm_pref_z", "u-95% CI"],
    pgt0 = 100 * mean(dr$b_llm_pref_z > 0),
    max_rhat = max(summarise_draws(dr)$rhat, na.rm = TRUE),
    divergences = n_div(fit)
  )
  message(sprintf("  %-34s %+.3f [%.3f, %.3f]  P>0 %.1f%%  Rhat %.3f  div %d",
                  str_remove(m, "^.*/"), out$est, out$lo, out$hi, out$pgt0,
                  out$max_rhat, out$divergences))
  out
})

f <- file.path(OUT_DIR, "llm_predicts_human_max.csv")
old <- read_csv(f, show_col_types = FALSE)
upd <- old %>% filter(!model %in% REFIT) %>% bind_rows(new_rows)
upd <- upd[match(old$model, upd$model), ]   # keep the original row order
write_csv(upd, f)
message("updated ", f)
