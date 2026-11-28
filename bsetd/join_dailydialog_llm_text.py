#!/usr/bin/env python3
"""Attach the DailyDialog utterance text to the DailyDialog-LLM soft labels.

The released file carries the annotations only, keyed by (dialog_id, turn_id).
DailyDialog itself is distributed under CC BY-NC-SA 4.0 by Li et al. (2017), so
we do not redistribute its text; you join it from your own copy.

Two sources are supported:

  --source txt  (default)  the official release, i.e. a directory holding
                           train/dialogues_train.txt,
                           validation/dialogues_validation.txt and
                           test/dialogues_test.txt
  --source hf              the HuggingFace mirror li2017dailydialog/daily_dialog

Both reproduce the same ordering, which is how dialog_id was assigned:

    dd_00000 .. dd_11117   train      (in file order)
    dd_11118 .. dd_12117   validation
    dd_12118 .. dd_13117   test

turn_id is the 0-based position of the utterance inside its dialogue, after
splitting the line on "__eou__" and dropping empty fragments.

Usage
-----
    python -m bsetd.join_dailydialog_llm_text --dailydialog-dir /path/to/dailydialog
    python -m bsetd.join_dailydialog_llm_text --source hf
    python -m bsetd.join_dailydialog_llm_text --source hf --out joined.parquet

The script refuses to write anything unless every one of the 102,979 released
rows finds exactly one utterance, so a silent misalignment cannot pass.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

SPLITS = ("train", "validation", "test")
EXPECTED_DIALOGUES = {"train": 11118, "validation": 1000, "test": 1000}
EXPECTED_ROWS = 102979
REPO = Path(__file__).resolve().parent.parent
LABELS = REPO / "data_processed" / "dailydialog_llm_softlabels.csv.gz"


def utterances_from_line(line: str) -> list[str]:
    """Split one DailyDialog line into utterances, exactly as the labels were built."""
    return [u.strip() for u in line.split("__eou__") if u.strip()]


def load_from_txt(root: Path) -> pd.DataFrame:
    rows = []
    d_idx = 0
    for split in SPLITS:
        path = root / split / f"dialogues_{split}.txt"
        if not path.exists():                       # some mirrors flatten the tree
            path = root / f"dialogues_{split}.txt"
        if not path.exists():
            sys.exit(f"not found: dialogues_{split}.txt under {root}")
        lines = path.read_text(encoding="utf-8").splitlines()
        if len(lines) != EXPECTED_DIALOGUES[split]:
            sys.exit(f"{split}: expected {EXPECTED_DIALOGUES[split]} dialogues, "
                     f"found {len(lines)}. This is not the official release.")
        for line in lines:
            for t, utt in enumerate(utterances_from_line(line)):
                rows.append((f"dd_{d_idx:05d}", t, utt))
            d_idx += 1
    return pd.DataFrame(rows, columns=["dialog_id", "turn_id", "utterance"])


def load_from_hf() -> pd.DataFrame:
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("pip install datasets, or use --source txt")
    ds = load_dataset("li2017dailydialog/daily_dialog", trust_remote_code=True)
    rows = []
    d_idx = 0
    for split in SPLITS:
        if len(ds[split]) != EXPECTED_DIALOGUES[split]:
            sys.exit(f"{split}: expected {EXPECTED_DIALOGUES[split]} dialogues, "
                     f"found {len(ds[split])}.")
        for ex in ds[split]:
            for t, utt in enumerate(u.strip() for u in ex["dialog"]):
                rows.append((f"dd_{d_idx:05d}", t, utt))
            d_idx += 1
    return pd.DataFrame(rows, columns=["dialog_id", "turn_id", "utterance"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--source", choices=("txt", "hf"), default="txt")
    ap.add_argument("--dailydialog-dir", type=Path,
                    help="directory of the official release (required for --source txt)")
    ap.add_argument("--out", type=Path,
                    default=REPO / "data_processed"
                                 / "dailydialog_llm_softlabels_with_text.parquet")
    args = ap.parse_args()

    if args.source == "txt" and args.dailydialog_dir is None:
        ap.error("--dailydialog-dir is required with --source txt")

    labels = pd.read_csv(args.labels)
    text = load_from_txt(args.dailydialog_dir) if args.source == "txt" else load_from_hf()

    merged = labels.merge(text, on=["dialog_id", "turn_id"], how="left", validate="1:1")
    missing = int(merged["utterance"].isna().sum())
    if len(merged) != EXPECTED_ROWS or missing:
        sys.exit(f"join failed: {len(merged)} rows, {missing} without text. "
                 f"Your DailyDialog copy does not match the official release.")

    cols = ["dialog_id", "turn_id", "split", "speaker_id", "utterance"]
    merged = merged[cols + [c for c in merged.columns if c not in cols]]
    if args.out.suffix == ".parquet":
        merged.to_parquet(args.out, index=False)
    else:
        merged.to_csv(args.out, index=False)

    agree = (merged["llm_modal_label"] == merged["dd_hard_label"]).mean()
    print(f"joined {len(merged):,} utterances across {merged.dialog_id.nunique():,} dialogues")
    print(f"LLM modal label agrees with the DailyDialog hard label on {agree:.1%}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
