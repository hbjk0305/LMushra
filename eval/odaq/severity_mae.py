"""Severity-rating MAE on the MUSHRA 0-100 scale, for the results slide.

The model's expected 1-5 severity (from p("1")..p("5"), severity_probs.py) is
mapped linearly onto MUSHRA: 1 (no audible difference) -> 100, 5 (very strong)
-> 0, i.e. pred = 100 - 25 * (E[s] - 1). MAE is taken against the mean of the
26 listeners per pair. Reference rows: one listener vs the mean of the other
25, and a constant guess of the overall mean rating.

Run: python eval/odaq/severity_mae.py NAME=RUN_DIR/severity_direct_mushra.csv ... [-o OUT.csv]
"""
import argparse, os
from pathlib import Path
import numpy as np, pandas as pd

RATINGS = os.environ.get("ODAQ_RATINGS", "/mnt/data2/hwangbo5/data/ODAQ/ODAQ_listening_test/ODAQ_results.csv")


def boot_ci(err, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    m = [err[rng.integers(0, len(err), len(err))].mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("-o", "--output", type=Path)
    a = ap.parse_args()
    rows, first = [], None
    for spec in a.runs:
        name, path = spec.split("=", 1)
        d = pd.read_csv(path).dropna(subset=["mushra"])
        first = d if first is None else first
        pred = 100 - 25 * (d.expected_severity - 1)
        err = (pred - d.mushra).abs().dropna().to_numpy()
        # linear calibration (in-sample), to separate offset/scale from ranking
        ok = d.expected_severity.notna()
        fit = np.polyval(np.polyfit(d.expected_severity[ok], d.mushra[ok], 1), d.expected_severity[ok])
        lo, hi = boot_ci(err)
        rows.append(dict(run=name, n=len(err), mae=err.mean(), mae_ci=f"{lo:.1f}-{hi:.1f}",
                         mean_bias=(pred - d.mushra).mean(), mae_linear_fit=np.abs(fit - d.mushra[ok]).mean()))
    # references on the same pairs
    r = pd.read_csv(RATINGS)
    keys = set(zip(first["item"], first["process"]))
    r = r[[k in keys for k in zip(r["item"], r["process"])]]
    g = r.groupby(["item", "process"]).score
    tot, cnt = g.transform("sum"), g.transform("count")
    loo = (tot - r.score) / (cnt - 1)
    per_subj = (r.score - loo).abs().groupby(r.subject).mean()
    rows.append(dict(run="one listener vs other 25", n=len(keys), mae=per_subj.mean(),
                     mae_ci=f"{per_subj.min():.1f}-{per_subj.max():.1f} (spread)"))
    err = (first.mushra - first.mushra.mean()).abs().to_numpy()
    rows.append(dict(run="constant (mean rating)", n=len(err), mae=err.mean()))
    out = pd.DataFrame(rows)
    print(out.round(3).to_string(index=False))
    if a.output:
        out.to_csv(a.output, index=False)


if __name__ == "__main__":
    main()
