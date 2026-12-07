#!/usr/bin/env python3
"""ViSQOL (audio mode, MOS-LQO 1-5) for every ODAQ reference/degraded pair.

Run (on enn, in the separate metrics env that has visqol-python installed):
  /data/aisaro2/envs/textmetrics/bin/python eval/odaq/visqol_score.py \
      eval/odaq/calibrated_llm-dac--v1-20261116-160324--checkpoint-30148/predictions_mushra.csv \
      -o eval/odaq/objective/visqol_mushra.csv

Uses visqol-python 3.8.0, a pure-Python port of Google's ViSQOL v3.3.3 that reports
matching MOS-LQO on the C++ conformance tests (audio mode, 48 kHz, its bundled SVR model).
The input CSV only supplies the pair list (item, process, paths are rebuilt from
ODAQ_ROOT) and the listener columns; the output keeps those columns and adds `visqol`, so it
can go straight into ranking_accuracy.py (metric `visqol`, higher = better quality).
"""

import argparse
import os
from pathlib import Path

import pandas as pd
from visqol import VisqolApi

ODAQ_ROOT = Path(os.environ.get("ODAQ_ROOT", "/data/aisaro2/ODAQ/ODAQ_listening_test"))
KEEP = ["processing method", "actual severity level", "item", "process", "mushra",
        "mushra_median", "n_listeners"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs_csv", type=Path, help="any run's predictions_mushra.csv")
    ap.add_argument("-o", "--output", type=Path, required=True)
    args = ap.parse_args()

    d = pd.read_csv(args.pairs_csv)[KEEP].copy()
    api = VisqolApi()
    api.create(mode="audio")
    scores = []
    for i, (item, proc) in enumerate(zip(d["item"], d["process"]), 1):
        ref = ODAQ_ROOT / item / "reference.wav"
        deg = ODAQ_ROOT / item / f"{proc}.wav"
        scores.append(api.measure(str(ref), str(deg)).moslqo)
        if i % 20 == 0:
            print(f"{i}/{len(d)}", flush=True)
    d["visqol"] = scores
    args.output.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(args.output, index=False, float_format="%.4f")
    print(args.output)


if __name__ == "__main__":
    main()
