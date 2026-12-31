## fit_human_maximal.R -----------------------------------------------------------
##
## Maximal by-participant random-effects versions of the two human models that
## were not maximal (Emily's Dec 2026 comments; the paper said "maximal" for all
## three). Written to *_max files so the current results stay in place until the
## old and new estimates have been compared.
##
## 1. LLM preference -> human choice, one logistic model per LLM:
##      alpha_answer ~ llm_pref_z + (llm_pref_z | participant) + (1 | Item)
##    (was (1 | participant) + (1 | Item); fit_llm_predicts_human.R)
##
## 2. Constraint model:
##      alpha_answer ~ Form + ... + BStress + trial_num_z + alpha_side
##                   + (Form + ... + BStress + trial_num_z + alpha_side | participant)
##                   + (1 | Item)
##    (was (trial_num_z + alpha_side | participant); human_prefs_analysis.Rmd)
##
## Data, predictors, contrasts, seed and sampler settings match the originals;
## only the random-effects structure changes. cmdstanr backend for speed.
##
## Writes Results/llm_predicts_human_max.csv and Results/human_constraints_max.csv,
## models/h2llm_max_*.rds and models/m_constraints_max.rds.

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
HUMAN_DIR  <- "../Data/human-responses"
SEED <- 964; ITER <- 4000; WARMUP <- 2000; CHAINS <- 4; CORES <- 4
set.seed(SEED)

llm   <- load_llm_data("../Data/llm-prefs")
human <- load_human_data(HUMAN_DIR, min_checks = 8)
trials <- human$trials

n_div <- function(fit) {
  np <- nuts_params(fit)
  sum(np$Value[np$Parameter == "divergent__"])
}

## ---- 1. LLM -> human, maximal ------------------------------------------------
llm_items <- llm$items %>%
  group_by(model) %>%
  mutate(llm_pref_z = preference / sd(preference)) %>%
  ungroup() %>%
  select(model, model_family, params, item_id, llm_pref_z)

h2l_trials <- trials %>% select(participant, item_id, Item, alpha_answer)
model_names <- levels(droplevels(factor(llm_items$model)))
message(length(model_names), " model(s); ", nrow(h2l_trials), " human trials")

h2l <- map_dfr(model_names, function(m) {
  d <- h2l_trials %>% inner_join(llm_items %>% filter(model == m), by = "item_id")
  fit <- brm(
    alpha_answer ~ llm_pref_z + (llm_pref_z | participant) + (1 | Item),
    data = d, family = bernoulli(link = "logit"),
    iter = ITER, warmup = WARMUP, chains = CHAINS, cores = CORES, seed = SEED,
    backend = "cmdstanr", refresh = 0,
    file = file.path(MODELS_DIR, paste0("h2llm_max_", make.names(m)))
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
  rm(fit, dr); gc(verbose = FALSE)
  message(sprintf("  %-34s %+.3f [%.3f, %.3f]  P>0 %.1f%%  Rhat %.3f  div %d",
                  str_remove(m, "^.*/"), out$est, out$lo, out$hi, out$pgt0,
                  out$max_rhat, out$divergences))
  out
})
write_csv(h2l, file.path(OUT_DIR, "llm_predicts_human_max.csv"))
message("wrote llm_predicts_human_max.csv")

## ---- 2. Constraint model, maximal --------------------------------------------
constraint_terms <- c("Form", "Percept", "Culture", "Power", "Intense",
                      "Freq", "Len", "Lapse", "BStress")
ctrl_terms <- c("trial_num_z", "alpha_side")
stopifnot(n_distinct(na.omit(trials$alpha_side)) > 1)

rhs <- paste(c(constraint_terms, ctrl_terms), collapse = " + ")
f_max <- as.formula(paste("alpha_answer ~", rhs,
                          "+ (", rhs, "| participant) + (1 | Item)"))
print(f_max)

t0 <- Sys.time()
m_max <- brm(
  f_max, data = trials, family = bernoulli(link = "logit"),
  iter = ITER, warmup = WARMUP, chains = CHAINS, cores = CORES, seed = SEED,
  backend = "cmdstanr", refresh = 200,
  file = file.path(MODELS_DIR, "m_constraints_max")
)
message(sprintf("constraint model elapsed: %.1f min",
                as.numeric(difftime(Sys.time(), t0, units = "mins"))))

s <- summary(m_max)
d <- as_draws_df(m_max) %>% as_tibble()
hc <- tibble(term = rownames(s$fixed)) %>%
  mutate(arm  = "constraints_max",
         est  = map_dbl(term, ~ median(d[[paste0("b_", .x)]])),
         err  = s$fixed[term, "Est.Error"],
         lo   = s$fixed[term, "l-95% CI"],
         hi   = s$fixed[term, "u-95% CI"],
         pgt0 = map_dbl(term, ~ 100 * mean(d[[paste0("b_", .x)]] > 0)))
write_csv(hc, file.path(OUT_DIR, "human_constraints_max.csv"))
cat(sprintf("\nconstraint model: max Rhat %.3f | divergences %d\n",
            max(summarise_draws(as_draws_df(m_max))$rhat, na.rm = TRUE),
            n_div(m_max)))
print(as.data.frame(hc), row.names = FALSE, digits = 3)
