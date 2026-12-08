#!/usr/bin/env python3
"""One row per run: acc_sig (ranking accuracy on significant listener pairs) for each probe,
the type-named rate, and an exact McNemar test of every probe against a baseline run.

  python eval/odaq/model_table.py [--baseline "DAC 30148"] [-o table.csv]

Runs and their directories are listed in RUNS below. Per run the probes come from
  predictions_mushra.csv            word_severity, clap_delta, correct_method (type named)
  severity_direct_mushra.csv        expected_severity (p(1-5) direct)
  severity_followup_mushra.csv      expected_severity (p(1-5) follow-up)
  predictions_<native>_text_mushra.csv  native_severity (serial-style JSON) or native_score (rubric or ver2 JSON, 0-100)
A missing file leaves the cell blank. Each cell is acc_sig [95% item-bootstrap CI].
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from ranking_accuracy import METRICS, RATINGS, bootstrap_ci, pairs, rating_matrix, score

HERE = Path(__file__).resolve().parent
RUNS = {
    "Baseline 7400": "sev-baseline--checkpoint-7400",
    "DAC 30148": "calibrated_llm-dac--v1-20261116-160324--checkpoint-30148",
    "EnCodec 25800": "calibrated_llm-encodec--v0-20261117-200735--checkpoint-25800",
    "Serial 5277/2262": "serial-dac--stage1-5277--stage2-2262",
    "Jackie heads0": "projector-dac--heads0-step6000",
    "Jackie cls1-reg1": "projector-dac--cls1-reg1-step4000",
    "Ting-yu caption": "tingyu-abx--caption-only",
    "Ting-yu cap+ABX": "tingyu-abx--caption-abx",
    "Rubric R1 750": "rubric-dac-R1--checkpoint-750",
    "Serial ver2 DAC": "serial-ver2-dac--stage1-2374--stage2-1017",
    "Serial ver2 EnCodec": "serial-ver2-encodec--stage1-2374--stage2-1017",
}
PROBES = [  # column, file, metric
    ("word_severity", "predictions_mushra.csv", "word_severity"),
    ("clap_delta", "predictions_mushra.csv", "clap_delta"),
    ("p_direct", "severity_direct_mushra.csv", "expected_severity"),
    ("p_followup", "severity_followup_mushra.csv", "expected_severity"),
    ("native_json", "predictions_native_text_mushra.csv", "native_severity"),
    ("native_json", "predictions_native_text_mushra.csv", "native_score"),  # ver2 prompt: 0-100 "severity"
    ("native_json", "predictions_rubric_text_mushra.csv", "native_score"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", default="DAC 30148")
    ap.add_argument("-o", "--output", type=Path)
    a = ap.parse_args()
    pr = pairs(rating_matrix(RATINGS), 0.05)
    sig = pr.sig.values
    print(f"{sig.sum()} significant pairs")

    right = {}  # (run, column) -> per-pair correctness (1 / 0.5 / 0)
    rows = []
    for run, d in RUNS.items():
        row = {"run": run}
        for col, fname, metric in PROBES:
            p = HERE / d / fname
            if not p.exists():
                continue
            df = pd.read_csv(p)
            c, sign = METRICS[metric]
            if c not in df or df[c].isna().all():
                continue
            r, _, _ = score(pr, dict(zip(zip(df.item, df.process), sign * df[c])))
            lo, hi = bootstrap_ci(pr, r, sig)
            right[run, col] = r
            row[col] = round(float(r[sig].mean()), 3)
            row[col + "_ci"] = f"{lo:.3f}-{hi:.3f}"
        p = HERE / d / "predictions_mushra.csv"
        if p.exists():
            df = pd.read_csv(p)
            proc = df[df["processing method"] != "reference"]
            row["type_named"] = round(float(proc.correct_method.astype(bool).mean()), 3)
            row["type_named_n"] = len(proc)
        rows.append(row)

    # Exact McNemar per probe against the baseline run (ties and missing count as wrong).
    for row in rows:
        for col in {c for c, _, _ in PROBES}:
            if (row["run"], col) not in right or (a.baseline, col) not in right or row["run"] == a.baseline:
                continue
            x = right[row["run"], col][sig] == 1
            y = right[a.baseline, col][sig] == 1
            b, c = int((x & ~y).sum()), int((~x & y).sum())
            row[col + "_mcnemar_p"] = round(binomtest(b, b + c).pvalue, 4) if b + c else 1.0

    t = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    show = ["run"] + [c for c in ["word_severity", "clap_delta", "p_direct", "p_followup", "native_json", "type_named"] if c in t]
    print(t[show].to_string(index=False))
    if a.output:
        t.to_csv(a.output, index=False)
        print(a.output)


if __name__ == "__main__":
    main()
