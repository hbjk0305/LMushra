#!/usr/bin/env python3
"""Paired comparison of two runs' within-item ranking accuracy on significant ODAQ pairs.
Exact McNemar on discordant pairs (ties/missing count as wrong) plus an item-resampling
bootstrap CI of the accuracy difference, since pairs within an item are not independent.
Run: python eval/odaq/ranking_mcnemar.py A=RUN_mushra.csv:METRIC B=RUN_mushra.csv:METRIC [...]
Each later run is compared against the first.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ranking_accuracy import METRICS, RATINGS, pairs, rating_matrix, score  # noqa: E402


def correct(pr, spec):
    name, rest = spec.split("=", 1)
    path, metric = rest.rsplit(":", 1)
    col, sign = METRICS[metric]
    d = pd.read_csv(path)
    right, _, _ = score(pr, dict(zip(zip(d.item, d.process), sign * d[col])))
    return name, right == 1


def main():
    pr = pairs(rating_matrix(RATINGS), 0.05)
    m = pr.sig.values & (pr.panel.values != 0)
    runs = [correct(pr, s) for s in sys.argv[1:]]
    base_name, base = runs[0]
    rng = np.random.default_rng(0)
    items = pr.item.values[m]
    uniq = np.unique(items)
    idx = {i: np.flatnonzero(items == i) for i in uniq}
    print(f"significant pairs: {m.sum()}; baseline {base_name}")
    print(f"{'run':38s} {'acc':>6s} {'base':>6s} {'diff':>7s}  {'95% CI (items)':>16s}  b10  b01  McNemar p")
    for name, r in runs[1:]:
        a, b = r[m], base[m]
        n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
        p = binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0
        diffs = []
        for _ in range(2000):
            s = np.concatenate([idx[i] for i in rng.choice(uniq, len(uniq))])
            diffs.append(a[s].mean() - b[s].mean())
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        print(f"{name:38s} {a.mean():6.3f} {b.mean():6.3f} {a.mean()-b.mean():+7.3f}  "
              f"[{lo:+.3f}, {hi:+.3f}]  {n10:4d} {n01:4d}  {p:.3g}")


if __name__ == "__main__":
    main()
