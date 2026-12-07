#!/usr/bin/env python3
"""Score model descriptions against metadata-built reference captions (FENSE, BERTScore).

Run (on enn, in the separate text-metrics env):
  /data/aisaro2/envs/textmetrics/bin/python eval/odaq/text_metrics.py \
      DAC30148=eval/odaq/calibrated_llm-dac--.../predictions_mushra.csv [NAME=...] \
      -o eval/odaq/text_metrics

Each ODAQ pair gets one reference caption written from its metadata: the processing
type (LP, PE, SH, TM, UN, or identical) and a severity word taken from the listeners'
mean MUSHRA score (the `mushra` column of compare_mushra.py's output). The references
are templates (REFERENCES below), so absolute scores depend on their wording; compare
runs with each other, not with published captioning numbers.

Per pair, against its own reference:
  fense      FENSE (Zhou et al. 2022): Sentence-BERT cosine (paraphrase-TinyBERT-L6-v2)
             times 0.1 when the fluency-error checker flags the candidate
  sbert_sim  the Sentence-BERT cosine alone
  bertscore  BERTScore F1 (roberta-large, layer 17, rescaled with the English baseline)
Type match (sbert / bertscore): the candidate is scored against all six type references
written with the same severity word; right when its own type scores highest (chance 1/6).

Outputs: OUT/pairs.csv (per run and pair), OUT/summary.csv (per run: means and 95%
item-bootstrap CIs), OUT/by_type.csv (per run and processing type).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from aac_metrics.functional import fense
from bert_score import score as bert_score

TYPES = ["LP", "PE", "SH", "TM", "UN", "reference"]

REFERENCES = {
    "LP": ("The processed audio is low-pass filtered: the high frequencies are removed, "
           "so it sounds muffled and duller than the reference. {sev}"),
    "PE": ("The processed audio has pre-echo: noise is smeared in just before transients "
           "and attacks, so note onsets sound blurred compared with the reference. {sev}"),
    "SH": ("The processed audio has spectral holes: some frequency bands drop out over time, "
           "so the timbre sounds hollow and unstable compared with the reference. {sev}"),
    "TM": ("The processed audio has a tonality mismatch: tonal components in the upper "
           "frequencies are replaced by noise-like sound, so they sound hissy instead of "
           "tonal compared with the reference. {sev}"),
    "UN": ("The processed audio has unmasked noise: coding noise in the upper frequencies is "
           "no longer masked by the music, so added noise is audible compared with the "
           "reference. {sev}"),
    "reference": ("No difference is perceptible: the processed audio is identical to the "
                  "reference and its quality is unchanged."),
}


def severity_sentence(mushra):
    if mushra < 20:
        return "The degradation is severe and greatly reduces the listening quality."
    if mushra < 40:
        return "The degradation is strong and clearly reduces the listening quality."
    if mushra < 60:
        return "The degradation is moderate and noticeably reduces the listening quality."
    if mushra < 80:
        return "The degradation is mild and slightly reduces the listening quality."
    return "The degradation is very slight and barely affects the listening quality."


def reference_caption(kind, mushra):
    return REFERENCES[kind].format(sev=severity_sentence(mushra))


def run_metrics(cands, refs, device):
    """Per-pair FENSE, SBERT similarity and BERTScore F1 for parallel lists."""
    _, f = fense(cands, [[r] for r in refs], device=device, verbose=0)
    _, _, b = bert_score(cands, refs, model_type="roberta-large", lang="en",
                          rescale_with_baseline=True, device=device, batch_size=32)
    get = lambda d, k: d[k].detach().cpu().numpy().astype(float)
    return get(f, "fense"), get(f, "sbert_sim"), b.numpy().astype(float)


def bootstrap_ci(values, items, n=2000, seed=0):
    df = pd.DataFrame({"v": values, "item": items}).dropna()
    groups = [g.v.values for _, g in df.groupby("item")]
    rng = np.random.default_rng(seed)
    means = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean()
             for _ in range(n)]
    return np.percentile(means, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="NAME=path/to/predictions_mushra.csv")
    ap.add_argument("-o", "--out", type=Path, default=Path("eval/odaq/text_metrics"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    all_pairs = []
    for spec in args.runs:
        name, path = spec.split("=", 1)
        d = pd.read_csv(path)
        d["kind"] = d["processing method"]
        d["response"] = d["response"].fillna("").astype(str).str.strip()
        d["ref_caption"] = [reference_caption(k, m) for k, m in zip(d.kind, d.mushra)]
        ok = d.response != ""
        c, r = d.response[ok].tolist(), d.ref_caption[ok].tolist()

        d["fense"] = d["sbert_sim"] = d["bertscore"] = np.nan
        d.loc[ok, "fense"], d.loc[ok, "sbert_sim"], d.loc[ok, "bertscore"] = run_metrics(c, r, args.device)

        # Type match: same candidate against every type's reference, same severity sentence.
        sb, bs = {}, {}
        for t in TYPES:
            rt = [reference_caption(t, m) for m in d.mushra[ok]]
            _, sb[t], bs[t] = run_metrics(c, rt, args.device)
        for label, table in (("type_match_sbert", sb), ("type_match_bertscore", bs)):
            best = np.array(TYPES)[np.argmax(np.stack([table[t] for t in TYPES]), axis=0)]
            d[label] = np.nan
            d.loc[ok, label] = (best == d.kind[ok].values).astype(float)
            d.loc[ok, label.replace("type_match", "best_type")] = best
        d.insert(0, "run", name)
        all_pairs.append(d)
        print(f"{name}: {ok.sum()} scored, {(~ok).sum()} empty", flush=True)

    pairs = pd.concat(all_pairs, ignore_index=True)
    pairs.to_csv(args.out / "pairs.csv", index=False)

    metrics = ["fense", "sbert_sim", "bertscore", "type_match_sbert", "type_match_bertscore"]
    rows = []
    for name, g in pairs.groupby("run", sort=False):
        row = {"run": name, "n_scored": int(g.fense.notna().sum())}
        for m in metrics:
            lo, hi = bootstrap_ci(g[m].values, g["item"].values)
            row[m], row[m + "_ci"] = g[m].mean(), f"{lo:.3f}-{hi:.3f}"
        rows.append(row)
    pd.DataFrame(rows).to_csv(args.out / "summary.csv", index=False, float_format="%.4f")

    by_type = pairs.groupby(["run", "kind"], sort=False)[metrics].mean().reset_index()
    by_type.to_csv(args.out / "by_type.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(rows).to_string(index=False))
    print(by_type.to_string(index=False))


if __name__ == "__main__":
    main()
