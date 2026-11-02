"""Per-model token counts for each binomial's two nouns.

Motivation: the length constraint is a syllable difference, and the models track
it consistently. But a language model never sees syllables, it sees tokens, so
the obvious alternative explanation is that Len is standing in for a
tokenization difference. This writes the token-based analogue so the two can be
compared directly, and so a Tok term can be fit alongside the nine constraints.

    Tok = n_tokens(word2) - n_tokens(word1)

which parallels Len = n_syllables(word2) - n_syllables(word1): positive means
the alphabetically first word is the shorter one, so positive favours the
alphabetical order under a "short first" preference.

Tok is *model-specific*, unlike every other constraint in this study. Each model
tokenizes with its own vocabulary, so there is one Tok column per model rather
than one shared column on the item set. That is the point: the question is
whether a model's own segmentation accounts for its apparent length sensitivity.

Both nouns are counted as they appear in the scored string, which is
`prompt + "word1 and word2"` with every prompt ending in a space. So each noun
is tokenized with a leading space and without special tokens; counting the bare
word would understate the count for byte-level BPE vocabularies, where " brooks"
and "brooks" are different tokens.

Output: Data/token_counts.csv, one row per (model, item) with the two counts and
their difference. Only tokenizers are downloaded, not weights.

Usage:
    python Scripts/compute_token_counts.py                 # every model
    python Scripts/compute_token_counts.py --models gpt2 pythia-160m
    python Scripts/compute_token_counts.py --dry-run
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

ITEMS_CANDIDATES = [
    os.path.join(ROOT, "Experiment", "novel_binoms_conditions.csv"),
    os.path.join(ROOT, "Data", "novel_binoms_conditions.csv"),
]
OUT_PATH = os.path.join(ROOT, "Data", "token_counts.csv")

# The scored model set. Kept in step with score_llm_prefs.py; the families with
# fewer than three sizes were dropped from the study, so they are absent here.
MODELS = [
    "gpt2",
    "gpt2-medium",
    "gpt2-large",
    "gpt2-xl",
    "EleutherAI/pythia-70m",
    "EleutherAI/pythia-160m",
    "EleutherAI/pythia-410m",
    "EleutherAI/pythia-1b",
    "EleutherAI/pythia-1.4b",
    "EleutherAI/pythia-2.8b",
    "EleutherAI/pythia-6.9b",
    "allenai/OLMo-7B-0424-hf",
    "allenai/OLMo-2-0425-1B",
    "allenai/Olmo-3-1025-7B",
    "Qwen/Qwen3-1.7B-Base",
    "Qwen/Qwen3-4B-Base",
    "Qwen/Qwen3-8B-Base",
    "znhoughton/opt-babylm-125m-20eps-seed964",
    "znhoughton/opt-babylm-350m-20eps-seed964",
    "znhoughton/opt-babylm-1.3b-20eps-seed964",
]


def load_items() -> pd.DataFrame:
    path = next((p for p in ITEMS_CANDIDATES if os.path.exists(p)), None)
    if path is None:
        raise SystemExit("conditions file not found")
    df = pd.read_csv(path)
    df = df[df["is_filler"] == 0].copy()
    rebuilt = df["word1"] + " and " + df["word2"]
    bad = df[df["Alpha"] != rebuilt]
    if len(bad):
        raise SystemExit(
            f"{len(bad)} item(s) where Alpha disagrees with word1/word2, "
            f"first: {bad.iloc[0]['item_id']}"
        )
    return df[["item_id", "word1", "word2"]].reset_index(drop=True)


def count_for_model(model_name: str, items: pd.DataFrame) -> pd.DataFrame:
    from transformers import AutoTokenizer

    cache = os.environ.get("BINOM_HF_CACHE") or None
    tok = AutoTokenizer.from_pretrained(
        model_name, cache_dir=cache, use_fast=True, trust_remote_code=False
    )

    def n(word: str) -> int:
        # Leading space: the noun always follows one in the scored string.
        return len(tok(" " + word, add_special_tokens=False)["input_ids"])

    # One count per distinct word rather than per item; the 444 items reuse a
    # much smaller noun vocabulary.
    vocab = pd.unique(pd.concat([items["word1"], items["word2"]]))
    counts = {w: n(w) for w in vocab}

    out = items.copy()
    out["model"] = model_name
    out["n_tok_word1"] = out["word1"].map(counts)
    out["n_tok_word2"] = out["word2"].map(counts)
    out["Tok"] = out["n_tok_word2"] - out["n_tok_word1"]
    return out[["model", "item_id", "word1", "word2",
                "n_tok_word1", "n_tok_word2", "Tok"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None,
                    help="substring filters; default is every model")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    models = MODELS
    if args.models:
        models = [m for m in MODELS
                  if any(f.lower() in m.lower() for f in args.models)]
        unknown = [f for f in args.models
                   if not any(f.lower() in m.lower() for m in MODELS)]
        if unknown:
            raise SystemExit("no model matches: " + ", ".join(unknown))

    items = load_items()
    print(f"{len(items)} items, {len(models)} model(s)")
    if args.dry_run:
        for m in models:
            print("  " + m)
        return

    frames = []
    for i, m in enumerate(models, 1):
        print(f"[{i}/{len(models)}] {m}", flush=True)
        try:
            frames.append(count_for_model(m, items))
        except Exception as exc:                      # noqa: BLE001
            print(f"  FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)

    if not frames:
        raise SystemExit("no model produced counts")

    out = pd.concat(frames, ignore_index=True)
    out.to_csv(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH}: {len(out)} rows, "
          f"{out['model'].nunique()} model(s)")

    # A quick look at how much the tokenizers actually differ on these items.
    summary = (out.groupby("model")["Tok"]
                  .agg(mean="mean", sd="std",
                       zero=lambda s: (s == 0).mean())
                  .reset_index())
    summary["zero"] = (100 * summary["zero"]).round(1)
    print("\nTok by model (zero% = items where both nouns take equally many "
          "tokens):")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
