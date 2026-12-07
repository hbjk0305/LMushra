#!/usr/bin/env python3
"""Descriptive and reliability statistics for the ODAQ MUSHRA ratings on our 160 pairs.

Run: python eval/odaq/mushra_stats.py [--ratings ODAQ_results.csv] [-o OUT_DIR]

Uses only the five methods in our eval set (LP, PE, SH, TM, UN; DE is dropped):
20 items x (5 levels + LP35 + LP70 + hidden reference) = 160 conditions, 26 listeners.
Writes CSVs to OUT_DIR (default eval/odaq/mushra_stats/) and prints a summary.
"""

import argparse
import itertools
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
RATINGS = os.environ.get("ODAQ_RATINGS", "/mnt/data2/hwangbo5/data/ODAQ/ODAQ_listening_test/ODAQ_results.csv")
LEVELS = {  # Q1 (strongest) .. Q5 (weakest), as in analyze.CONDITIONS
    "LP": ("LP50", "LP90", "LP105", "LP120", "LP150"),
    "PE": ("PE_4096_MS_NMR10", "PE_2048_MS_NMR10", "PE_1024_MS_NMR10", "PE_2048_MS_NMR16", "PE_1024_MS_NMR16"),
    "SH": ("SH70_MS", "SH50_MS", "SH30_MS", "SH20_MS", "SH10_MS"),
    "TM": ("TM3k", "TM5k", "TM7k", "TM9k", "TM10.5k"),
    "UN": ("UN3k", "UN5k", "UN7k", "UN9k", "UN10.5k"),
}
SHARED = ("AmateurOnPurpose", "CreatureFromTheBlackjackTable")


def load(path):
    r = pd.read_csv(path)
    r = r[r.method.isin(LEVELS)].copy()
    r["family"] = r.item.str.split("_").str[0]
    level = {p: i + 1 for ps in LEVELS.values() for i, p in enumerate(ps)}
    r["role"] = np.select([r.process == "reference", r.process.isin(["LP35", "LP70"])],
                          ["reference", "anchor"], "processed")
    r["level"] = r.process.map(level)
    r["shared_item"] = r.item.str.split("_", n=1).str[1].isin(SHARED)
    return r


def ci95(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def summarize(g):
    lo, hi = ci95(g.score)
    return pd.Series({"n": len(g), "mean": g.score.mean(), "ci_lo": lo, "ci_hi": hi, "sd": g.score.std(),
                      "median": g.score.median(), "q1": g.score.quantile(.25), "q3": g.score.quantile(.75)})


def icc(m):
    """ICC(2,1) and ICC(2,k), two-way random, absolute agreement. m: targets x raters."""
    n, k = m.shape
    gm = m.mean()
    msr = k * ((m.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((m.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((m - m.mean(1, keepdims=True) - m.mean(0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return ((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n),
            (msr - mse) / (msr + (msc - mse) / n))


def holm(p):
    p = np.asarray(p); order = np.argsort(p); out = np.empty_like(p); run = 0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i]); out[i] = min(run, 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ratings", default=RATINGS)
    ap.add_argument("-o", "--out", default=HERE / "mushra_stats", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    r = load(a.ratings)
    m = r.pivot_table(index=["item", "process"], columns="subject", values="score")  # 160 x 26
    print(f"{r.item.nunique()} items, {len(m)} conditions, {m.shape[1]} listeners, {len(r)} ratings")
    pd.set_option("display.width", 160, "display.precision", 1)

    # 1. Conditions: mean per (item, process); overall distribution by role.
    cond = r.groupby(["family", "item", "process", "role", "level"], dropna=False).apply(summarize, include_groups=False).reset_index()
    cond.to_csv(a.out / "conditions.csv", index=False)
    print("\n## Mean score per condition, by role (distribution over conditions)")
    print(cond.groupby("role")["mean"].describe()[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]])

    # 2. Method x level (pooled over items and listeners).
    lv = r[r.role == "processed"].groupby(["family", "level"]).apply(summarize, include_groups=False).reset_index()
    anc = r[r.role != "processed"].groupby("process").apply(summarize, include_groups=False)
    lv.to_csv(a.out / "method_level.csv", index=False); anc.to_csv(a.out / "anchors_reference.csv")
    print("\n## Mean score (95% CI) by method and level, Q1 = strongest")
    print(lv.assign(cell=lambda d: d["mean"].round(1).astype(str) + " [" + d.ci_lo.round(0).astype(int).astype(str)
                    + "-" + d.ci_hi.round(0).astype(int).astype(str) + "]")
          .pivot(index="family", columns="level", values="cell"))
    print("\n## Anchors and hidden reference (all 20 items)")
    print(anc[["n", "mean", "ci_lo", "ci_hi", "sd", "median"]])
    am = r[r.role == "anchor"].groupby(["family", "process"]).score.mean().unstack()
    print("Anchor mean by method family (same filter, different items):"); print(am)

    # 3. Monotonicity: does the mean score rise from Q1 to Q5 within each item?
    rows = []
    for item, g in r[r.role == "processed"].groupby("item"):
        mu = g.groupby("level").score.mean().sort_index()
        rho = stats.spearmanr(mu.index, mu.values).statistic
        rows.append({"item": item, "family": g.family.iat[0], "rho_level_score": rho,
                     "monotone": bool(np.all(np.diff(mu.values) >= 0)),
                     "range_Q1_Q5": mu.iat[-1] - mu.iat[0], **{f"Q{k}": v for k, v in mu.items()}})
    mono = pd.DataFrame(rows); mono.to_csv(a.out / "monotonicity.csv", index=False)
    print(f"\n## Severity ordering within item: {mono.monotone.sum()}/20 items strictly ordered Q1<=...<=Q5; "
          f"median Spearman(level, mean score) = {mono.rho_level_score.median():.2f}")
    print(mono.groupby("family")[["rho_level_score", "range_Q1_Q5"]].mean())
    print("Items not monotone:", ", ".join(mono.loc[~mono.monotone, "item"]))

    # 4. Which processed levels can listeners tell from the hidden reference? (paired Wilcoxon, Holm)
    ref = r[r.role == "reference"].set_index(["item", "subject"]).score
    rows = []
    for (item, proc), g in r[r.role != "reference"].groupby(["item", "process"]):
        s = g.set_index("subject").score
        d = ref.loc[item].reindex(s.index) - s
        p = stats.wilcoxon(d, zero_method="zsplit").pvalue if d.abs().sum() else 1.0
        rows.append({"item": item, "process": proc, "family": g.family.iat[0], "level": g.level.iat[0],
                     "mean_drop": d.mean(), "p": p})
    vr = pd.DataFrame(rows); vr["p_holm"] = holm(vr.p.values); vr["audible"] = vr.p_holm < .05
    vr.to_csv(a.out / "vs_reference.csv", index=False)
    print(f"\n## Distinguishable from the hidden reference (paired Wilcoxon, Holm over {len(vr)}): "
          f"{vr.audible.sum()}/{len(vr)}")
    print(vr[vr.process.isin(sum(LEVELS.values(), ()))].pivot_table(index="family", columns="level",
                                                                     values="audible", aggfunc="sum"))

    # 5. Within-item pairwise discriminability (all 28 pairs of the 8 conditions per item).
    rows = []
    for item, g in m.groupby(level="item"):
        g = g.droplevel("item")
        for x, y in itertools.combinations(g.index, 2):
            d = g.loc[x] - g.loc[y]
            p = stats.wilcoxon(d, zero_method="zsplit").pvalue if d.abs().sum() else 1.0
            rows.append({"item": item, "a": x, "b": y, "diff": d.mean(), "p": p,
                         "has_ref": "reference" in (x, y)})
    pw = pd.DataFrame(rows); pw["sig"] = pw.p < .05
    pw.to_csv(a.out / "pairs.csv", index=False)
    print(f"\n## Within-item pairs significantly different (p<.05, uncorrected): {pw.sig.sum()}/{len(pw)} "
          f"({pw.sig.mean():.0%}); without the reference: {(pw.sig & ~pw.has_ref).sum()}/{(~pw.has_ref).sum()}")
    print("Median |mean difference| of significant / non-significant pairs: "
          f"{pw.loc[pw.sig, 'diff'].abs().median():.1f} / {pw.loc[~pw.sig, 'diff'].abs().median():.1f}")

    # 6. Listener reliability and post-screening (ITU-R BS.1534-3 sec. 4.1.2).
    X = m.to_numpy(float)
    rows = []
    for j, s in enumerate(m.columns):
        rest = np.delete(X, j, 1).mean(1)
        lis = r[r.subject == s]
        rows.append({"subject": s,
                     "rho_vs_rest": stats.spearmanr(X[:, j], rest).statistic,
                     "mean_score": X[:, j].mean(), "sd_score": X[:, j].std(),
                     "ref_below_90_items": int((lis[lis.role == "reference"].score < 90).sum()),
                     "lp35_above_90_items": int((lis[lis.process == "LP35"].score > 90).sum())})
    ls = pd.DataFrame(rows)
    ls["fails_bs1534"] = (ls.ref_below_90_items > .15 * 20) | (ls.lp35_above_90_items > .15 * 20)
    ls.to_csv(a.out / "listeners.csv", index=False)
    i1, ik = icc(X)
    half = []
    rng = np.random.default_rng(0)
    for _ in range(1000):
        p = rng.permutation(X.shape[1]); h = X.shape[1] // 2
        c = stats.pearsonr(X[:, p[:h]].mean(1), X[:, p[h:]].mean(1)).statistic
        half.append(2 * c / (1 + c))
    print(f"\n## Listener agreement over the 160 conditions\n"
          f"ICC(2,1) single listener = {i1:.2f};  ICC(2,k) mean of 26 = {ik:.2f};  "
          f"split-half (Spearman-Brown) = {np.mean(half):.3f}\n"
          f"Leave-one-out Spearman (listener vs. other 25): median {ls.rho_vs_rest.median():.2f}, "
          f"range {ls.rho_vs_rest.min():.2f}-{ls.rho_vs_rest.max():.2f}\n"
          f"Listener mean score: range {ls.mean_score.min():.0f}-{ls.mean_score.max():.0f} (scale use differs)\n"
          f"BS.1534 post-screening (>15% of items with ref<90 or LP35>90): {ls.fails_bs1534.sum()} of 26 would be excluded")
    print(ls.sort_values("rho_vs_rest").head(5)[["subject", "rho_vs_rest", "mean_score",
                                                 "ref_below_90_items", "lp35_above_90_items"]].to_string(index=False))

    # 7. Variance decomposition of processed-pair scores (sequential sums of squares).
    p = r[r.role == "processed"].copy()
    tot = ((p.score - p.score.mean()) ** 2).sum()
    shares, res = {}, p.score - p.score.mean()
    for f in ["family", "level", "item", "subject"]:
        fit = res.groupby(p[f]).transform("mean"); shares[f] = (fit ** 2).sum() / tot; res = res - fit
    shares["residual (listener x condition)"] = (res ** 2).sum() / tot
    print("\n## Share of variance in processed-pair ratings (sequential, in this order)")
    for k, v in shares.items():
        print(f"  {k:32s} {v:5.1%}")

    # 8. Shared vs own items at the same method and level.
    sh = p.groupby(["family", "shared_item"]).score.mean().unstack()
    sh.columns = ["own items", "shared items"]
    print("\n## Mean processed score, own vs shared items"); print(sh)
    print(f"\nCSVs written to {a.out}")


if __name__ == "__main__":
    main()
