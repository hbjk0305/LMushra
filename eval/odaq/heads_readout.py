#!/usr/bin/env python3
"""Score Jackie's projector heads (family + severity) on the ODAQ pairs, without the LLM.

Readout as in origin/jackiel4/train docs/projector_warmup_dataset_plan.md: DAC encoder
(pre-quantization, pooled x4) -> language projector -> mean-pool each clip over its
length -> degraded minus reference -> family_head (4 logits) and severity_head (scalar,
trained on [0, 1], higher = more degraded).
Family order is assumed to be FAMILIES below (scripts/select_projector_warmup.py); the
head was trained only on LP/SH/UN/QN and is a probe, not a classifier for PE/TM.
Run: $SWIFT_PYTHON eval/odaq/heads_readout.py ARTIFACT_PROJECTOR.pt --mushra RUN/predictions_mushra.csv (paths from RUN/predictions.csv) -o OUT.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from latent_probe import Dac, load_mono  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lmushra.dac_audio import DacProjector  # noqa: E402

FAMILIES = ("LP", "SH", "UN", "QN")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--mushra", type=Path, required=True, help="any *_mushra.csv (pairs, paths, ratings)")
    ap.add_argument("-o", "--output", type=Path, required=True)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    proj = DacProjector(1024, 4096)
    proj.load_state_dict({k.split(".", 1)[1]: v for k, v in state.items() if k.startswith("language_projector.")})
    fam_w, fam_b = state["family_head.weight"].float().to(dev), state["family_head.bias"].float().to(dev)
    sev_w, sev_b = state["severity_head.weight"].float().to(dev), state["severity_head.bias"].float().to(dev)
    proj = proj.float().to(dev).eval()
    enc = Dac(dev)

    d = pd.read_csv(args.mushra)
    paths = pd.read_csv(args.mushra.with_name(args.mushra.name.replace("_mushra.csv", ".csv")))
    assert len(paths) == len(d) and (paths["response"] == d["response"]).all(), "rows do not line up"
    d.insert(0, "degraded path", paths["degraded path"])
    d.insert(0, "reference path", paths["reference path"])
    cache = {}

    @torch.no_grad()
    def pooled(path):
        if path not in cache:
            z = torch.from_numpy(enc(load_mono(path, enc.sr))).to(dev)  # [frames, 1024]
            cache[path] = proj(z).mean(0)
        return cache[path]

    rows = []
    for ref, deg in zip(d["reference path"], d["degraded path"]):
        diff = pooled(deg) - pooled(ref)
        logits = fam_w @ diff + fam_b
        p = torch.softmax(logits, 0).cpu().numpy()
        rows.append(dict(head_severity=float(sev_w @ diff + sev_b),
                         head_family=FAMILIES[int(p.argmax())], **{f"p_{f}": float(x) for f, x in zip(FAMILIES, p)}))
    out = pd.concat([d.drop(columns=[c for c in d if c.startswith(("head_", "p_"))]), pd.DataFrame(rows)], axis=1)
    out.to_csv(args.output, index=False)

    proc = out["processing method"] != "reference"
    s = spearmanr(out.head_severity[proc], out.mushra[proc])
    print(f"Spearman(head_severity, MUSHRA), processed pairs: {s.statistic:+.2f} (p={s.pvalue:.2g}, n={proc.sum()})")
    for m, g in out[proc].groupby("processing method"):
        r = spearmanr(g.head_severity, g.mushra).statistic
        print(f"  {m}: rho {r:+.2f}  family argmax {g.head_family.value_counts().to_dict()}")
    print(f"identical pairs: head_severity {out.head_severity[~proc].mean():.3f} "
          f"vs processed mean {out.head_severity[proc].mean():.3f}")
    print(args.output)


if __name__ == "__main__":
    main()
