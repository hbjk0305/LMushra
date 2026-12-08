#!/usr/bin/env python3
"""Score runs trained on the JSON severity prompt (artifact / estimated_severity / description).

Two steps, around the usual analyze.py -> clap_score.py -> compare_mushra.py chain:
  python eval/odaq/native_json.py split PREDICTIONS_native.jsonl
      -> PREDICTIONS_native_text.jsonl: response = the JSON "description" (raw text when
         the output is not valid JSON), plus native_artifact and native_severity
  python eval/odaq/native_json.py merge PREDICTIONS_native_text.jsonl PREDICTIONS_native_text_mushra.csv
      -> adds native_severity (none 0 .. severe 4, blank if unparsed) and native_artifact
         columns, which ranking_accuracy.py reads as the native_severity metric.
Rubric-JSON runs (degradation_type / description / mushra_score 0-100) work the same way:
native_artifact = degradation_type and native_score = mushra_score (ranking metric native_score).
The ver2 prompt (text_prompt_ver2.txt) names the same 0-100 quality "severity"; it is read the same way.
"""
import argparse
import csv
import json
from pathlib import Path

SEVERITY = {"none": 0, "very_mild": 1, "mild": 2, "moderate": 3, "severe": 4}


def parse(text):
    try:
        out = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    return out if isinstance(out, dict) else None


def split(src):
    dst = src.with_name(src.stem + "_text.jsonl")
    parsed = 0
    with src.open() as f, dst.open("w") as g:
        for line in f:
            rec = json.loads(line)
            j = parse(rec["response"])
            if j is not None:
                parsed += 1
                rec["response"] = str(j.get("description") or "").strip() or rec["response"]
            rec["native_artifact"] = (j.get("artifact") or j.get("degradation_type")) if j else None
            rec["native_severity"] = SEVERITY.get(j.get("estimated_severity")) if j else None
            score = j.get("mushra_score") if j else None
            if score is None and j and isinstance(j.get("severity"), (int, float)):
                score = j["severity"]  # ver2 prompt: 0-100 quality, higher = closer to the reference
            rec["native_score"] = score if isinstance(score, (int, float)) else None
            g.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{dst}: valid JSON for {parsed} rows")


def merge(text_jsonl, mushra_csv):
    recs = [json.loads(line) for line in text_jsonl.open()]
    rows = list(csv.DictReader(mushra_csv.open()))
    assert len(recs) == len(rows), (len(recs), len(rows))
    for rec, row in zip(recs, rows):
        assert rec["response"].strip() == row["response"].strip(), "row order differs"
        sev = rec.get("native_severity")
        row["native_severity"] = "" if sev is None else float(sev)
        row["native_artifact"] = rec.get("native_artifact") or ""
        score = rec.get("native_score")
        row["native_score"] = "" if score is None else float(score)
    extra = ("native_severity", "native_artifact", "native_score")
    fields = [k for k in rows[0] if k not in extra] + list(extra)
    with mushra_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"{mushra_csv}: added native_severity, native_artifact and native_score")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["split", "merge"])
    ap.add_argument("paths", nargs="+", type=Path)
    a = ap.parse_args()
    split(a.paths[0]) if a.step == "split" else merge(*a.paths)
