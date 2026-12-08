#!/usr/bin/env python3
"""Score rubric-prompt (JSON) predictions on ODAQ against the 21 non-calibration listeners.

Plan: https://claude.ai/artifact/6BRCr6sXFo966EiFn8SRYz (Evaluation section).

  python eval/rubric/score_odaq.py PRED.jsonl [PRED.jsonl ...] [--out-dir DIR]

Each PRED.jsonl is swift infer output (fields `response`, `audios`). For each run this prints
the parse rate, type accuracy, identical-control result and score agreement with listeners,
and writes <pred stem>_scored.csv next to it (one row per pair). PE/TM conditions are
skipped (v1 scope), so a run on the full 160 pairs is scored on the same 120 pairs.
"""

import argparse
import importlib.util
import json
import os
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_spec = importlib.util.spec_from_file_location("rubric_prompt", Path(__file__).with_name("prompt.py"))
rp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rp)

RATINGS = os.environ.get("ODAQ_RATINGS", "/data/aisaro2/ODAQ/ODAQ_listening_test/ODAQ_results.csv")
# These 5 listeners helped build the est_quality curves used as training labels.
CALIBRATION_LISTENERS = {"DEID10", "DEID2", "DEID256", "USLA12", "USLG03"}


def true_type(process: str) -> str | None:
    if process == "reference":
        return "none"
    for t in ("LP", "SH", "UN"):
        if process.startswith(t):
            return t
    return None  # PE / TM: out of v1 scope


def listener_means(path: str) -> pd.DataFrame:
    r = pd.read_csv(path)
    r["listener"] = r.subject.str.split(": ").str[-1]
    r = r[~r.listener.isin(CALIBRATION_LISTENERS)]
    assert r.listener.nunique() == 21, r.listener.nunique()
    return r.groupby(["item", "process"]).score.agg(mushra="mean", n_listeners="count").reset_index()


def ver2_to_rubric(text: str) -> str:
    """hwangbo's ver2 prompt (text_prompt_ver2.txt) answers {severity, degradation_type, description},
    where severity is the same 0-100 quality (higher = closer to the reference). Rename it to
    mushra_score so the rubric parser scores it; any other text is returned unchanged."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return text
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return text
    if not isinstance(obj, dict) or set(obj) != {"severity", "degradation_type", "description"}:
        return text
    obj = {"degradation_type": obj["degradation_type"], "description": obj["description"], "mushra_score": obj["severity"]}
    return json.dumps(obj, ensure_ascii=False)


def lenient_score(text: str):
    """Score field even when strict parsing fails, to tell format errors from missing scores."""
    m = re.search(r'"mushra_score"\s*:\s*(-?\d+(?:\.\d+)?)', text.replace('\\"', '"'))
    return float(m.group(1)) if m else np.nan


def load(pred_path: Path, means: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for line in pred_path.open():
        rec = json.loads(line)
        ref, deg = rec["audios"]
        process = "reference" if ref == deg else Path(deg).stem
        ttype = true_type(process)
        if ttype is None:
            continue
        resp = rec.get("response") or ""
        resp = ver2_to_rubric(resp)
        strict = rp.parse_response(resp)
        # Zero-shot models write the JSON with escaped quotes ({\"degradation_type\": ...});
        # score those too, but keep the strict parse rate as the format metric.
        parsed = strict or rp.parse_response(resp.replace('\\"', '"'))
        rows.append({
            "item": Path(ref).parent.name, "process": process, "true_type": ttype,
            "strict_parsed": strict is not None, "parsed": parsed is not None,
            "pred_type": parsed["degradation_type"] if parsed else None,
            "pred_score": parsed["mushra_score"] if parsed else np.nan,
            "lenient_score": lenient_score(resp),
            "description": parsed["description"] if parsed else None,
            "response": resp,
        })
    d = pd.DataFrame(rows).merge(means, on=["item", "process"], how="left", validate="one_to_one")
    assert d.mushra.notna().all(), "pair without ratings"
    return d


def within_item_accuracy(d: pd.DataFrame, margin: float = 5.0):
    """Share of same-item condition pairs whose listener means differ by >= margin that the model orders correctly (ties = wrong)."""
    hits = total = 0
    for _, g in d[d.parsed].groupby("item"):
        for (_, a), (_, b) in combinations(g.iterrows(), 2):
            if abs(a.mushra - b.mushra) < margin:
                continue
            total += 1
            hits += np.sign(a.pred_score - b.pred_score) == np.sign(a.mushra - b.mushra)
    return hits / total if total else np.nan, total


def report(name: str, d: pd.DataFrame) -> dict:
    p = d[d.parsed]
    ident = d[d.true_type == "none"]
    proc = d[d.true_type != "none"]
    acc, n_pairs = within_item_accuracy(d)
    out = {
        "run": name, "pairs": len(d),
        "parse_rate": d.strict_parsed.mean(),
        "parse_rate_unescaped": d.parsed.mean(),
        "score_found": d.lenient_score.notna().mean(),
        "type_acc": (p.pred_type == p.true_type).mean() if len(p) else np.nan,
        "identical_ok": sum(rp.says_identical(t, s) for t, s in zip(ident.pred_type, ident.pred_score)),
        "identical_n": len(ident),
        "false_none": int((proc.pred_type == "none").sum()),  # processed pairs answered "none", any score
        "false_none_n": len(proc),
        "spearman": spearmanr(p.pred_score, p.mushra).statistic if p.pred_score.nunique() > 1 else np.nan,
        "mae": (p.pred_score - p.mushra).abs().mean(),
        "bias": (p.pred_score - p.mushra).mean(),
        "within_item_acc": acc, "within_item_pairs": n_pairs,
        "distinct_scores": p.pred_score.nunique(),
    }
    print(f"\n== {name} ==")
    for k, v in out.items():
        print(f"  {k:18s} {v:.3f}" if isinstance(v, float) else f"  {k:18s} {v}")
    if len(p):
        print("  type confusion (rows = true):")
        print(pd.crosstab(p.true_type, p.pred_type).to_string().replace("\n", "\n    ").join(["    ", ""]))
        print("  most common scores:", p.pred_score.astype(int).value_counts().head(6).to_dict())
    bad = d[~d.parsed].response.head(2).tolist()
    for b in bad:
        print("  unparsed:", repr(b[:200]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", nargs="+", type=Path)
    ap.add_argument("--summary", type=Path, help="write the summary table to this CSV")
    args = ap.parse_args()
    means = listener_means(RATINGS)
    rows = []
    for pred in args.predictions:
        d = load(pred, means)
        d.to_csv(pred.with_name(pred.stem + "_scored.csv"), index=False)
        rows.append(report(str(pred.parent.name + "/" + pred.name), d))
    if args.summary:
        pd.DataFrame(rows).to_csv(args.summary, index=False)
        print(f"\nsummary -> {args.summary}")


if __name__ == "__main__":
    main()
