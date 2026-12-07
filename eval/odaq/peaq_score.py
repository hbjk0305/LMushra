#!/usr/bin/env python3
"""PEAQ (ITU-R BS.1387) ODG and Distortion Index for every ODAQ reference/degraded pair.

Run (on enn; any env with pandas):
  GST_PLUGIN_PATH=/data/aisaro2/tools/gstpeaq/lib/gstreamer-1.0 \
  $SWIFT_PYTHON eval/odaq/peaq_score.py \
      eval/odaq/calibrated_llm-dac--v1-20261116-160324--checkpoint-30148/predictions_mushra.csv \
      -o eval/odaq/objective/peaq_mushra.csv

Uses GstPEAQ 0.6.1 (HSU-ANT, github.com/HSU-ANT/gstpeaq), built from source on enn into
/data/aisaro2/tools/gstpeaq against the system GStreamer 1.20 (headers from the Ubuntu
-dev packages, unpacked under /data/aisaro2/tools/sysroot; its unit test passes).
Both versions are computed:
  peaq_odg / peaq_di          basic version (the conformance-tested one; main column)
  peaq_adv_odg / peaq_adv_di  advanced version
ODG runs from about -4 (very annoying) to 0 (imperceptible); identical pairs land near +0.2.
Like visqol_score.py, the input CSV only supplies the pair list and the listener columns, and
the output can go straight into ranking_accuracy.py (higher = better quality).
"""

import argparse
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ODAQ_ROOT = Path(os.environ.get("ODAQ_ROOT", "/data/aisaro2/ODAQ/ODAQ_listening_test"))
PEAQ = os.environ.get("PEAQ_BIN", "/data/aisaro2/tools/gstpeaq/bin/peaq")
PLUGIN_DIR = "/data/aisaro2/tools/gstpeaq/lib/gstreamer-1.0"
KEEP = ["processing method", "actual severity level", "item", "process", "mushra",
        "mushra_median", "n_listeners"]


def peaq(ref, deg, advanced):
    cmd = [PEAQ] + (["--advanced"] if advanced else []) + [str(ref), str(deg)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=600).stdout
    odg = re.search(r"Objective Difference Grade:\s*(-?[\d.]+)", out)
    di = re.search(r"Distortion Index:\s*(-?[\d.]+)", out)
    if not (odg and di):
        raise RuntimeError(f"unexpected PEAQ output for {deg}:\n{out}")
    return float(odg.group(1)), float(di.group(1))


def score(pair):
    item, proc = pair
    ref = ODAQ_ROOT / item / "reference.wav"
    deg = ODAQ_ROOT / item / f"{proc}.wav"
    return peaq(ref, deg, False) + peaq(ref, deg, True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs_csv", type=Path, help="any run's predictions_mushra.csv")
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("-j", "--jobs", type=int, default=8)
    args = ap.parse_args()
    os.environ.setdefault("GST_PLUGIN_PATH", PLUGIN_DIR)

    d = pd.read_csv(args.pairs_csv)[KEEP].copy()
    with ThreadPoolExecutor(args.jobs) as ex:
        res = list(ex.map(score, zip(d["item"], d["process"])))
    d[["peaq_odg", "peaq_di", "peaq_adv_odg", "peaq_adv_di"]] = res
    args.output.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(args.output, index=False, float_format="%.4f")
    print(args.output)


if __name__ == "__main__":
    main()
