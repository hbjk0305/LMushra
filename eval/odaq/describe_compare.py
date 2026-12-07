#!/usr/bin/env python3
"""What do the descriptions say? One table over all runs, scored with the same rules.

Run:
  $SWIFT_PYTHON eval/odaq/describe_compare.py NAME=predictions.{jsonl,csv} [...] \
      -o eval/odaq/objective/describe_compare.csv

Input is a run's predictions.jsonl (swift output) or an analyze.py CSV. Processing types
are detected with analyze.py's METHOD_PATTERNS, so the numbers match earlier write-ups.

Identical pairs (20 hidden-reference controls; the right answer is "no difference"):
  ident_says_same      says the clips are the same / no audible difference (SAME cue)
  ident_claims_change  says something changed: names a processing type or uses a LOSS cue,
                       and does not say they are the same
  ident_names_type     names some processing type, and which one most often (ident_top_type)
Processed pairs (140):
  correct_named        the true type is among the types named
  only_correct         the true type is the only type named
  wrong_only           some type is named, but never the true one
  no_type              no type cue at all
  says_same_processed  claims no difference on a processed pair (false "identical")
  correct_<T>          correct_named within each true type T (LP has 40 pairs, others 25)
  top_confusion        most frequent wrong type named, as "TRUE->NAMED share"
All pairs:
  distinct             number of distinct responses (out of 160)
  top_response_share   share of pairs that get the single most common response
CIs: 95% bootstrap over pairs (2000 resamples) for the headline rates, in *_ci columns.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import METHOD_PATTERNS, actual_condition

SAME = re.compile(
    r"\b(?:identical|indistinguishable|unchanged|unaltered|unprocessed|transparent)\b"
    r"|\bno (?:(?:audible|perceptible|noticeable|discernible|significant|apparent|clear|"
    r"obvious|meaningful)\s+)?(?:differences?|changes?|degradation|processing|artifacts?)\b"
    r"|\b(?:sounds?|is|are|appears?) (?:to be )?(?:the same|essentially the same|nearly the same)\b"
    r"|\bsame as the reference\b",
    re.I,
)
LOSS = re.compile(
    r"\b(?:reduc\w*|loss|lost|less|lower\w*|decreas\w*|degrad\w*|muffled|dull\w*|attenuat\w*|"
    r"removed|artifacts?|distort\w*|noise|noisier|shift|deviation|alter\w*)\b", re.I)
TYPES = list(METHOD_PATTERNS)


def load(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        rows = []
        for line in path.open():
            if line.strip():
                r = json.loads(line)
                rows.append((r["audios"][0], r["audios"][1], r["response"]))
        d = pd.DataFrame(rows, columns=["ref", "deg", "response"])
    else:
        d = pd.read_csv(path).rename(columns={"reference path": "ref", "degraded path": "deg"})
        d = d[["ref", "deg", "response"]]
    d["response"] = d["response"].fillna("").astype(str)
    d["true"] = [actual_condition(Path(a), Path(b))[0] for a, b in zip(d.ref, d.deg)]
    for t, pat in METHOD_PATTERNS.items():
        d[t] = d.response.str.contains(pat, case=False, regex=True)
    d["n_named"] = d[TYPES].sum(axis=1)
    d["same"] = d.response.str.contains(SAME)
    d["loss"] = d.response.str.contains(LOSS)
    return d


def ci(x, rng, n=2000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return ""
    bs = rng.choice(x, size=(n, len(x))).mean(axis=1)
    return f"{np.percentile(bs, 2.5):.2f}-{np.percentile(bs, 97.5):.2f}"


def summarize(name, d, rng):
    ident = d[d.true == "reference"]
    proc = d[d.true != "reference"]
    s = {"run": name, "n": len(d), "n_identical": len(ident)}

    claims = (~ident.same) & ((ident.n_named > 0) | ident.loss)
    s["ident_says_same"] = ident.same.mean()
    s["ident_says_same_ci"] = ci(ident.same, rng)
    s["ident_claims_change"] = claims.mean()
    s["ident_claims_change_ci"] = ci(claims, rng)
    s["ident_names_type"] = (ident.n_named > 0).mean()
    named = Counter(t for _, r in ident.iterrows() for t in TYPES if r[t])
    s["ident_top_type"] = (f"{named.most_common(1)[0][0]} {named.most_common(1)[0][1] / len(ident):.0%}"
                           if named else "")

    correct = np.array([r[r.true] for _, r in proc.iterrows()])
    only = correct & (proc.n_named.values == 1)
    wrong_only = (~correct) & (proc.n_named.values > 0)
    s["correct_named"] = correct.mean()
    s["correct_named_ci"] = ci(correct, rng)
    s["only_correct"] = only.mean()
    s["only_correct_ci"] = ci(only, rng)
    s["wrong_only"] = wrong_only.mean()
    s["no_type"] = (proc.n_named == 0).mean()
    s["says_same_processed"] = proc.same.mean()
    for t in TYPES:
        g = proc[proc.true == t]
        s[f"correct_{t}"] = g[t].mean() if len(g) else np.nan
    conf = Counter()
    for _, r in proc.iterrows():
        for t in TYPES:
            if t != r.true and r[t]:
                conf[(r.true, t)] += 1
    if conf:
        (a, b), k = conf.most_common(1)[0]
        s["top_confusion"] = f"{a}->{b} {k / (proc.true == a).sum():.0%}"
    counts = d.response.value_counts()
    s["distinct"] = len(counts)
    s["top_response_share"] = counts.iloc[0] / len(d)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="NAME=path/to/predictions.{jsonl,csv}")
    ap.add_argument("-o", "--output", type=Path)
    ap.add_argument("--pairs", type=Path, help="optional per-pair CSV with the cue flags")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    rows, per_pair = [], []
    for spec in args.runs:
        name, path = spec.split("=", 1)
        d = load(path)
        rows.append(summarize(name, d, rng))
        per_pair.append(d.assign(run=name))
    t = pd.DataFrame(rows)
    with pd.option_context("display.width", 250, "display.max_columns", 60):
        print(t.drop(columns=[c for c in t if c.endswith("_ci")]).round(2).to_string(index=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(args.output, index=False, float_format="%.4f")
        print(args.output)
    if args.pairs:
        pd.concat(per_pair).to_csv(args.pairs, index=False)


if __name__ == "__main__":
    main()
