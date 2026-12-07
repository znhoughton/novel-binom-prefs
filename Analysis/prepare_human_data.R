## prepare_human_data.R -------------------------------------------------------
##
## Turns the raw Pavlovia exports into the de-identified files that the models
## and the writeup actually read.
##
## The raw exports carry SONA participant IDs, which are institution-linked and
## re-identifiable by anyone with SONA access, so they are kept out of the
## repository (see .gitignore). This script applies the cleaning and exclusions
## in load_human_data.R, relabels every participant with an arbitrary code, and
## writes three CSVs that contain no identifier of any kind:
##
##   Data/human-trials.csv        one row per retained novel-item trial; this is
##                                the exact input the brms models are fit on
##   Data/human-participants.csv  one row per participant seen, with the
##                                attention-check counts and exclusion status
##   Data/human-checks.csv        the scored attention-check trials
##
## Run from Analysis/ after adding or replacing anything in
## Data/human-responses/. The outputs are committed; the inputs are not.
##
## The relabelling is seeded, so re-running on the same set of participants
## reproduces the same codes and the committed CSVs do not churn. It is a
## one-way map: no crosswalk is written, here or anywhere else in the repo. The
## codes are assigned in shuffled order rather than by arrival or by ID, so a
## code carries no information about who the participant was or when they ran.

suppressPackageStartupMessages({
  library(tidyverse)
})

source("load_human_data.R")

RAW_DIR  <- "../Data/human-responses"
OUT_DIR  <- "../Data"
SEED     <- 964

set.seed(SEED)

d <- load_human_data(RAW_DIR)

## --- the pseudonym map ------------------------------------------------------
## Sort first so the input to sample() does not depend on file order, then
## shuffle, so P01 is not the first participant to run.
ids  <- sort(unique(as.character(d$participants$participant)))
## Code width follows the participant count, so every code is the same length
## and they sort correctly. Fixed-width "P%02d" silently produced a mix of P01
## and P100 once the sample passed 99, which then failed the format check below.
CODE_W   <- max(2, nchar(as.character(length(ids))))
CODE_FMT <- paste0("P%0", CODE_W, "d")
CODE_RE  <- sprintf("^P[0-9]{%d}$", CODE_W)
code <- setNames(sprintf(CODE_FMT, seq_along(ids)), sample(ids))

## Columns that identify a participant or a session, beyond the SONA id itself.
## `__participant` is Pavlovia's own id and is a second, independent identifier;
## `date` and `__datetime` are per-session timestamps, which single a
## participant out in a sample this size. Nothing in the analysis code reads any
## of these. Dropping them here is what makes the relabelling worth anything:
## renaming `participant` while shipping `__participant` would disclose exactly
## what it set out to protect.
IDENTIFYING <- c("__participant", "__session", "__datetime", "__experimentName",
                 "date", "session", "expName", "OS", "psychopyVersion")

relabel <- function(df) {
  df %>%
    mutate(participant = factor(code[as.character(participant)],
                                levels = sprintf(CODE_FMT, seq_along(ids)))) %>%
    select(-any_of(IDENTIFYING))
}

if (anyNA(code[as.character(d$trials$participant)])) {
  stop("a trial carries a participant that is not in the participant summary")
}

trials <- relabel(d$trials)
checks <- relabel(d$checks)

## Carry the exclusion reason through, so load_human_prepared() can rebuild the
## `excluded` table without needing the pilot IDs.
parts <- d$participants %>%
  left_join(d$excluded %>% select(participant, reason), by = "participant") %>%
  relabel() %>%
  arrange(participant)

dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)
write_csv(trials, file.path(OUT_DIR, "human-trials.csv"))
write_csv(checks, file.path(OUT_DIR, "human-checks.csv"))
write_csv(parts,  file.path(OUT_DIR, "human-participants.csv"))

## --- the post-task SONA survey ----------------------------------------------
## Written through the same pseudonym map as the files above, so P07 is the same
## person in all of them. Two shapes, because they serve different readers:
##
##   Data/human-post-survey.csv       long, one row per participant per
##                                    question; what the analysis code reads
##   Data/human-post-survey-wide.csv  one row per participant, one column per
##                                    question; what gets sent to a collaborator
##
## Participants who failed the attention checks are kept. The survey asks about
## the participant pool, and an inattentive participant is part of that pool, so
## excluding them would bias exactly the thing being measured. `keep` is in the
## long file for anyone who wants the retained subset instead.
survey_files <- character(0)
if (nrow(d$survey)) {
  survey <- d$survey %>% relabel() %>% arrange(participant, q_id)

  ## Question order comes from the conditions file rather than from the data,
  ## so the wide file reads in the order participants saw the questions even if
  ## nobody reached the last one.
  q_order <- read_csv(file.path("../Experiment", "sona_survey_questions.csv"),
                      show_col_types = FALSE, progress = FALSE) %>%
    filter(post_survey_Q_type != "info") %>%
    pull(post_survey_Q_id)
  q_order <- q_order[q_order %in% survey$q_id]

  wide <- survey %>%
    filter(q_id %in% q_order) %>%
    ## A repeated participant/question pair would turn the pivoted cell into a
    ## list and write something unreadable, so collapse to the last answer. The
    ## loader warns separately if this ever fires.
    group_by(participant, q_id) %>%
    slice_tail(n = 1) %>%
    ungroup() %>%
    mutate(q_id = factor(q_id, levels = q_order)) %>%
    select(participant, q_id, answer) %>%
    arrange(participant, q_id) %>%
    pivot_wider(names_from = q_id, values_from = answer)

  write_csv(survey, file.path(OUT_DIR, "human-post-survey.csv"))
  write_csv(wide,   file.path(OUT_DIR, "human-post-survey-wide.csv"))
  survey_files <- c("human-post-survey.csv", "human-post-survey-wide.csv")
} else {
  message("no post-task survey responses in this export; ",
          "human-post-survey.csv not written")
}

## --- make sure nothing identifying survived ---------------------------------
## Checked on the written files rather than on the data frames, so what is
## verified is what would actually be committed. The test is per cell and exact:
## a substring test flags any six-digit id that happens to fall inside a
## coefficient, since an AbsPref_c of -0.1234560 contains "123456", which is
## noise rather than disclosure.
for (nm in c("human-trials.csv", "human-checks.csv", "human-participants.csv",
             survey_files)) {
  back <- read_csv(file.path(OUT_DIR, nm), show_col_types = FALSE,
                   progress = FALSE)

  left <- names(back)[names(back) %in% IDENTIFYING]
  if (length(left)) {
    stop(nm, " still carries identifying column(s): ",
         paste(left, collapse = ", "), ". Not safe to publish.")
  }

  bad <- names(back)[vapply(back, function(v)
    any(as.character(v) %in% ids, na.rm = TRUE), logical(1))]
  if (length(bad)) {
    stop(nm, " still has raw participant id(s) in column(s): ",
         paste(bad, collapse = ", "), ". Not safe to publish.")
  }

  if ("participant" %in% names(back) &&
      !all(grepl(CODE_RE, as.character(back$participant)))) {
    stop(nm, " has participant values that are not relabelled codes.")
  }
}

message("wrote human-trials.csv: ", nrow(trials), " trials, ",
        n_distinct(trials$participant), " retained participant(s)")
message("wrote human-participants.csv: ", nrow(parts), " participant(s), ",
        sum(!parts$keep), " excluded")
message("wrote human-checks.csv: ", nrow(checks), " attention-check trial(s)")
message("no raw participant ids appear in any of the three files")
