#!/usr/bin/env python3
"""Build a blinded sheet for a small human check of model descriptions on ODAQ.

Run: python eval/odaq/make_rating_sheet.py NAME=RUN_DIR [NAME=RUN_DIR ...] \
         [--per-run 25] -o eval/odaq/human_check

Samples --per-run descriptions from each run's predictions_mushra.csv (stratified over the
processing types and the identical controls, the same pairs for every run so runs can be
compared), shuffles them, and writes:
  rating_sheet.csv  what raters see: row id, item, condition audio file names, the
                    description, and empty answer columns
  key.csv           row id -> run, processing type, severity level, listener MUSHRA
                    (keep away from raters until they are done)
Raters listen with listen_page.py (or any player) to reference.wav vs the condition file and
fill, per row:
  type_correct      yes / partly / no: does the description name the right kind of change?
                    (for an identical pair: yes = it says there is no difference)
  severity_correct  too_weak / about_right / too_strong
  false_claim       yes / no: does it state something clearly not audible?
  notes             free text
Two or three raters over the same sheet give agreement (Cohen's / Fleiss' kappa) and a
check of which automatic metric (regex type naming, word severity, FENSE) tracks people.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="NAME=RUN_DIR")
    ap.add_argument("--per-run", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("-o", "--out", type=Path, default=Path("eval/odaq/human_check"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    first = pd.read_csv(Path(args.runs[0].split("=", 1)[1]) / "predictions_mushra.csv")
    kinds = sorted(first["processing method"].unique())
    per_kind = int(np.ceil(args.per_run / len(kinds)))
    chosen = []
    for k in kinds:
        idx = np.flatnonzero(first["processing method"].values == k)
        chosen += rng.choice(idx, min(per_kind, len(idx)), replace=False).tolist()
    chosen = sorted(rng.choice(chosen, args.per_run, replace=False).tolist())

    rows = []
    for spec in args.runs:
        name, d = spec.split("=", 1)
        m = pd.read_csv(Path(d) / "predictions_mushra.csv")
        for i in chosen:
            r = m.iloc[i]
            rows.append(dict(run=name, item=r["item"], condition=f"{r['process']}.wav",
                             type=r["processing method"], level=r["actual severity level"],
                             mushra=r["mushra"], description=r["response"]))
    df = pd.DataFrame(rows).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    df.insert(0, "row", np.arange(1, len(df) + 1))
    args.out.mkdir(parents=True, exist_ok=True)
    sheet = df[["row", "item", "condition", "description"]].assign(
        type_correct="", severity_correct="", false_claim="", notes="")
    sheet.to_csv(args.out / "rating_sheet.csv", index=False)
    df[["row", "run", "item", "condition", "type", "level", "mushra"]].to_csv(
        args.out / "key.csv", index=False)
    print(f"{len(df)} rows ({len(chosen)} pairs x {len(args.runs)} runs) -> {args.out}")


if __name__ == "__main__":
    main()
