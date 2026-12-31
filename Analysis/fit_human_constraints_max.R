## fit_human_constraints_max.R -----------------------------------------------------------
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

## Part 2 of fit_human_maximal.R split out so it can run in parallel with the
## 20 LLM -> human fits. Identical specification and seed.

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
