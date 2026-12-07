#!/usr/bin/env python3
"""Score model outputs on the in-distribution held-out sample (200 validation pairs).

Run (metrics env):
  /data/aisaro2/envs/textmetrics/bin/python eval/heldout/analyze_heldout.py \
      DAC30148=eval/heldout/dac30148 ENC25800=eval/heldout/enc25800 -o eval/heldout/results

The sample is 50 random pairs per type (LP, QN, SH, UN) from the training data's validation
split (val.jsonl of calibrated_llm, never trained on), built in eval/heldout/meta.jsonl.
Each pair has the true caption, the processing parameter and `est_quality`, the training
pipeline's ODAQ-calibrated quality estimate (0-100, higher = better; a model of quality,
not listener ratings).

Each RUN_DIR needs predictions.jsonl; severity_direct.jsonl is used when present.
The true captions are scored the same way as a run named CAPTION (the ceiling for any
metric that reads the text).

Per run:
  fense, bertscore    against the true caption (only meaningful for model runs)
  type_named          analyze.py's regex cues for the pair's type (QN: QN_PATTERN below)
  rank_word, rank_expected
                      within-type pairwise ranking accuracy against est_quality, over pairs
                      whose est_quality differs by >= 10 points; ties and missing count 0.5
  rho_word, rho_expected
                      Spearman with est_quality, pooled over types (sign flipped so higher
                      is better)
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ODAQ = Path(__file__).resolve().parents[1] / "odaq"
sys.path.insert(0, str(ODAQ))
from analyze import METHOD_PATTERNS  # noqa: E402
from compare_mushra import word_severity  # noqa: E402
from severity_probs import digit_probs  # noqa: E402
import re  # noqa: E402

QN_PATTERN = r"\b(?:added |background |broadband |quantization )?noise\b|\bhiss\w*|\bgrain\w*|\bbackground texture\b"
PATTERNS = {**METHOD_PATTERNS, "QN": QN_PATTERN}
MIN_GAP = 10.0


def load_run(run_dir, n):
    preds = [json.loads(l) for l in (run_dir / "predictions.jsonl").open() if l.strip()]
    assert len(preds) == n, (run_dir, len(preds))
    out = pd.DataFrame({"response": [p.get("response") or "" for p in preds]})
    sev = run_dir / "severity_direct.jsonl"
    if sev.exists():
        recs = [json.loads(l) for l in sev.open() if l.strip()]
        exp = []
        for r in recs:
            p = digit_probs(r)
            mass = sum(p.values())
            exp.append(sum(int(k) * v for k, v in p.items()) / mass if mass > 0 else np.nan)
        out["expected"] = exp
    return out


def rank_acc(meta, score):
    """Within-type pairwise agreement of `score` (higher = better) with est_quality."""
    right = []
    for _, g in meta.assign(s=score).groupby("type"):
        for (_, a), (_, b) in itertools.combinations(g.iterrows(), 2):
            gap = a.est_quality - b.est_quality
            if abs(gap) < MIN_GAP:
                continue
            if np.isnan(a.s) or np.isnan(b.s) or a.s == b.s:
                right.append(0.5)
            else:
                right.append(float(np.sign(a.s - b.s) == np.sign(gap)))
    return np.mean(right), len(right)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="NAME=RUN_DIR")
    ap.add_argument("--meta", type=Path, default=Path(__file__).with_name("meta.jsonl"))
    ap.add_argument("-o", "--out", type=Path, default=Path(__file__).with_name("results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = pd.DataFrame([json.loads(l) for l in args.meta.open()])

    runs = {"CAPTION": pd.DataFrame({"response": meta.caption})}
    for spec in args.runs:
        name, d = spec.split("=", 1)
        runs[name] = load_run(Path(d), len(meta))

    from aac_metrics.functional import fense
    from bert_score import score as bert_score

    rows, pairs = [], []
    for name, r in runs.items():
        d = meta[["sample_id", "type", "param", "est_quality"]].copy()
        d["run"], d["response"] = name, r.response.values
        d["word"] = d.response.map(word_severity)
        d["type_named"] = [bool(re.search(PATTERNS[t], txt, re.I)) for t, txt in zip(d.type, d.response)]
        if "expected" in r:
            d["expected"] = r.expected.values
        row = {"run": name, "n": len(d)}
        if name != "CAPTION":
            ok = d.response.str.strip() != ""
            c, refs = d.response[ok].tolist(), meta.caption[ok].tolist()
            _, f = fense(c, [[x] for x in refs], verbose=0)
            _, _, b = bert_score(c, refs, model_type="roberta-large", lang="en",
                                 rescale_with_baseline=True, batch_size=32)
            d.loc[ok, "fense"] = f["fense"].numpy()
            d.loc[ok, "bertscore"] = b.numpy()
            row["fense"], row["bertscore"] = d.fense.mean(), d.bertscore.mean()
        row["type_named"] = d.type_named.mean()
        for t in ("LP", "QN", "SH", "UN"):
            row[f"type_named_{t}"] = d.type_named[d.type == t].mean()
        for col in ("word", "expected"):
            if col not in d:
                continue
            row[f"rank_{col}"], row["n_rank_pairs"] = rank_acc(d, -d[col].astype(float))
            row[f"rho_{col}"] = -spearmanr(d[col], d.est_quality, nan_policy="omit").statistic
            row[f"missing_{col}"] = d[col].isna().mean()
        rows.append(row)
        pairs.append(d)

    pd.concat(pairs).to_csv(args.out / "pairs.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "summary.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
