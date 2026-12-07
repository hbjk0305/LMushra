#!/usr/bin/env python3
"""Does the model listen? Compare descriptions of the real pairs with audio ablations.

Run (metrics env, after make_ablation_requests.py and the DECODE_TAG=swapped/mismatched runs):
  /data/aisaro2/envs/textmetrics/bin/python eval/odaq/ablation_compare.py \
      DAC30148=eval/odaq/calibrated_llm-dac--...--checkpoint-30148 [NAME=RUN_DIR ...] \
      -o eval/odaq/objective/ablation.csv

For each run and ablation (swapped, mismatched), over the 160 ODAQ requests:
  same_text        ablated description is word-for-word the original one
  sim_to_original  mean Sentence-BERT cosine (paraphrase-TinyBERT-L6-v2) with the original
  sim_random       reference point: mean cosine between originals of two different pairs
                   in the same run (what "unrelated description" looks like for this model)
  says_worse       description claims a loss/degradation in the second clip (LOSS cue)
  says_better      description claims an improvement (GAIN cue); for swapped pairs the
                   second clip IS the clean reference, so this is the right answer
  says_different   description says the content differs (DIFF cue); for mismatched pairs
                   the two clips are different recordings, so this is the right answer
Swapped and mismatched identical-reference controls are left out of says_* (the swap of an
identical pair is still identical).
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

LOSS = (r"\b(?:reduc\w*|loss|lost|less|lower\w*|decreas\w*|degrad\w*|muffled|dull\w*|"
        r"attenuat\w*|removed|artifacts?|distort\w*|noise)\b")
GAIN = (r"\b(?:improv\w*|enhanc\w*|clearer|brighter|cleaner|richer|more (?:detail\w*|clarity|"
        r"high[- ]frequenc\w*|presence|brightness)|increased (?:clarity|detail|brightness|"
        r"high[- ]frequenc\w*)|restored|extended)\b")
DIFF = (r"\b(?:different|unrelated|another|distinct|separate)\b[^.]{0,30}\b(?:content|recording|"
        r"piece|music|instrument\w*|song|signal|source|material|track)s?\b|"
        r"\bnot (?:the same|a processed version)\b|\bcompletely different\b")


def load(path):
    return [json.loads(l).get("response") or "" for l in path.open() if l.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="NAME=RUN_DIR with predictions{,_swapped,_mismatched}.jsonl")
    ap.add_argument("--requests", type=Path, default=Path(__file__).with_name("requests.local.enn.jsonl"))
    ap.add_argument("-o", "--output", type=Path, required=True)
    args = ap.parse_args()

    reqs = [json.loads(l) for l in args.requests.open() if l.strip()]
    processed = np.array([Path(r["audios"][1]).stem != "reference" for r in reqs])
    model = SentenceTransformer("sentence-transformers/paraphrase-TinyBERT-L6-v2")
    emb = lambda xs: model.encode(xs, normalize_embeddings=True, convert_to_numpy=True)
    rng = np.random.default_rng(0)

    rows = []
    for spec in args.runs:
        name, d = spec.split("=", 1)
        d = Path(d)
        orig = load(d / "predictions.jsonl")
        e0 = emb(orig)
        perm = rng.permutation(len(orig))
        perm = np.where(perm == np.arange(len(orig)), np.roll(perm, 1), perm)
        sim_random = float((e0 * e0[perm]).sum(1).mean())
        has = lambda txt, pat: np.array([bool(re.search(pat, t, re.I)) for t in txt])
        rows.append(dict(run=name, condition="original", same_text=1.0, sim_to_original=1.0,
                         sim_random=sim_random,
                         says_worse=has(orig, LOSS)[processed].mean(),
                         says_better=has(orig, GAIN)[processed].mean(),
                         says_different=has(orig, DIFF)[processed].mean()))
        for tag in ("swapped", "mismatched"):
            f = d / f"predictions_{tag}.jsonl"
            if not f.exists():
                continue
            abl = load(f)
            assert len(abl) == len(orig), f
            sim = (e0 * emb(abl)).sum(1)
            rows.append(dict(run=name, condition=tag,
                             same_text=float(np.mean([a == b for a, b in zip(abl, orig)])),
                             sim_to_original=float(sim.mean()), sim_random=sim_random,
                             says_worse=has(abl, LOSS)[processed].mean(),
                             says_better=has(abl, GAIN)[processed].mean(),
                             says_different=has(abl, DIFF)[processed].mean()))
    t = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.output, index=False, float_format="%.4f")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
