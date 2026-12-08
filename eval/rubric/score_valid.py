"""Score rubric-JSON predictions on a validation rung (e.g. valid480).

  python eval/rubric/score_valid.py META.jsonl PRED.jsonl [PRED.jsonl ...] [--out DIR]

PRED files are swift infer outputs (`response`, `labels`) in the same row order as META
(several files are concatenated in the order given). Reports parse rate, type accuracy and
confusion, score Spearman / MAE (all, continuous-only), identical-pair results, and
description diversity. Identical pairs use the shared rule in prompt.py (type "none" and
score >= 80), reported with the false-"none" rate on processed pairs. Writes per-pair rows to DIR/scored.jsonl and a summary to DIR/summary.json.
"""
import argparse
import collections
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

_spec = importlib.util.spec_from_file_location("rubric_prompt", Path(__file__).with_name("prompt.py"))
rp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rp)

TYPES = ["LP", "QN", "SH", "UN", "none"]


def parse(text):
    try:
        d = json.loads(text)
        if isinstance(d, dict):
            return d
    except (json.JSONDecodeError, TypeError):
        pass
    m = re.search(r"\{.*\}", text or "", re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


def score_stats(gold, pred):
    gold, pred = np.asarray(gold, float), np.asarray(pred, float)
    if len(gold) < 3:
        return {"n": int(len(gold))}
    return {"n": int(len(gold)), "spearman": round(float(spearmanr(gold, pred).statistic), 3),
            "mae": round(float(np.abs(gold - pred).mean()), 2),
            "pred_distinct": int(len(set(pred.round().tolist())))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meta")
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    meta = [json.loads(l) for l in open(a.meta)]
    preds = [json.loads(l) for f in a.preds for l in open(f)]
    assert len(meta) == len(preds), (len(meta), len(preds))

    rows = []
    for m, p in zip(meta, preds):
        gold = json.loads(p["labels"])
        d = parse(p["response"])
        ok = d is not None and {"degradation_type", "description", "mushra_score"} <= d.keys()
        score = d.get("mushra_score") if ok else None
        rows.append({"pair_id": m["pair_id"], "artifact": m["artifact"], "level": m["processing_level"],
                     "gold_type": gold["degradation_type"], "gold_score": m["score"],
                     "parsed": ok, "pred_type": d.get("degradation_type") if ok else None,
                     "pred_score": score if isinstance(score, (int, float)) else None,
                     "pred_desc": d.get("description") if ok else None, "response": p["response"]})

    n = len(rows)
    ok = [r for r in rows if r["parsed"]]
    s = {"n": n, "parsed": len(ok), "type_acc": round(sum(r["pred_type"] == r["gold_type"] for r in rows) / n, 3)}
    s["type_acc_by_gold"] = {t: f'{sum(r["pred_type"] == t for r in rows if r["gold_type"] == t)}/'
                                f'{sum(r["gold_type"] == t for r in rows)}' for t in TYPES}
    conf = collections.Counter((r["gold_type"], r["pred_type"]) for r in rows)
    s["confusion"] = {g: {str(p): c for (gg, p), c in sorted(conf.items(), key=str) if gg == g} for g in TYPES}
    sc = [r for r in ok if r["pred_score"] is not None]
    s["score_all"] = score_stats([r["gold_score"] for r in sc], [r["pred_score"] for r in sc])
    cont = [r for r in sc if r["level"] == "continuous"]
    s["score_continuous"] = score_stats([r["gold_score"] for r in cont], [r["pred_score"] for r in cont])
    s["score_continuous_by_type"] = {t: score_stats([r["gold_score"] for r in cont if r["artifact"] == t],
                                                    [r["pred_score"] for r in cont if r["artifact"] == t])
                                     for t in TYPES[:4]}
    ident = [r for r in rows if r["gold_type"] == "none"]
    s["identical"] = {"n": len(ident),
                      "ok": sum(rp.says_identical(r["pred_type"], r["pred_score"]) for r in ident),
                      "called_none": sum(r["pred_type"] == "none" for r in ident),
                      f"score_ge_{rp.IDENTICAL_MIN_SCORE}": sum((r["pred_score"] or 0) >= rp.IDENTICAL_MIN_SCORE for r in ident),
                      "mean_score": round(float(np.mean([r["pred_score"] for r in ident if r["pred_score"] is not None] or [np.nan])), 1)}
    nonid = [r for r in rows if r["gold_type"] != "none"]
    s["false_none"] = sum(r["pred_type"] == "none" for r in nonid)  # processed pairs answered "none", any score
    s["false_none_n"] = len(nonid)
    s["distinct_descriptions"] = {t: len({r["pred_desc"] for r in ok if r["pred_type"] == t})
                                  for t in TYPES}
    s["pred_type_counts"] = dict(collections.Counter(str(r["pred_type"]) for r in rows))

    print(json.dumps(s, indent=1))
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "scored.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        (out / "summary.json").write_text(json.dumps(s, indent=1) + "\n")


if __name__ == "__main__":
    main()
