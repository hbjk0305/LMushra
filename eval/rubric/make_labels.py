#!/usr/bin/env python3
"""Turn Tingyu's curated V2 caption data into rubric-prompt / JSON-answer training rows (sprint LMR-2).

Plan: https://claude.ai/artifact/6BRCr6sXFo966EiFn8SRYz (step 2). Sprint: https://claude.ai/artifact/Sn9juxKwWyow4Ti9ZL6b8G.
Standard library only, so it runs on nnn next to the data (the train metadata is 10.7 GB and is streamed once).

Input (mixed_dev_v1/):
  train: train.balanced.jsonl + train.balanced.ids.jsonl (line-aligned pair_ids) + train.metadata.jsonl (keyed by pair_id)
  valid: valid.caption.jsonl + valid.metadata.jsonl (line-aligned)

Each caption row keeps its two audios; the user turn becomes eval/rubric/prompt.py's rubric prompt and the
assistant turn becomes make_label(artifact, description, estimated_quality_mean). Every join is checked: the
degraded path must contain the pair_id (identical pairs: both audios the same file), and the row's caption must
equal the metadata description.

Outputs, for --out X.jsonl:
  X.jsonl          swift rows {"messages": [...], "audios": [ref, processed]}
  X.meta.jsonl     one line per row, same order: pair_id, artifact, level, score, category, corpus, ... (for rungs/analysis)
  X.summary.json   score range per artifact x processing level (fixed levels should be single curve values)
  --sample-out S   stratified rows for the hand check (CSV)

  python3 make_labels.py --caption valid.caption.jsonl --metadata valid.metadata.jsonl --out valid.rubric.jsonl
  python3 make_labels.py --caption train.balanced.jsonl --ids train.balanced.ids.jsonl \\
      --metadata train.metadata.jsonl --out train.rubric.jsonl --sample-out train.sample100.csv
"""

import argparse
import csv
import importlib.util
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

_spec = importlib.util.spec_from_file_location("rubric_prompt", Path(__file__).with_name("prompt.py"))
rp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rp)

IDENTITY_SCORE = 100  # Tingyu's convention for exact identities

# Caption checks, recorded per row in X.meta.jsonl ("flags") so rungs can filter (LMR-3); the label is unchanged.
# broken_grammar: curation deleted a severity hedge ("subtle", "slight") and left its article: "a but limited
#   impact", "a increase in", "with a more effect". ~9% of changed train captions (2026-12-07).
# sh_hf_only: an SH caption that only describes high-frequency loss (reads like LP; no holes/gaps cue). The rate is
#   flat across SH levels and scores (a caption-template choice, not the audio), so LMR-3 can drop these rows freely.
BROKEN_GRAMMAR = re.compile(
    r"\ba (but|and|[aeiou]\w+)\b|\ba (more|less) (effect|loss|absence|reduction|change|presence|impact|increase)\b",
    re.I)
HF_CUE = re.compile(r"high[- ]frequenc|higher frequenc|bright|muffl|top band|upper[- ]frequenc", re.I)
HOLES_CUE = re.compile(r"hole|gap|notch|retained frequencies|absen[tc]|missing|spectral regions|intermittent|flutter|swirl",
                       re.I)


def caption_flags(artifact: str, caption: str) -> list[str]:
    flags = []
    if BROKEN_GRAMMAR.search(caption):
        flags.append("broken_grammar")
    if artifact == "SH" and HF_CUE.search(caption) and not HOLES_CUE.search(caption):
        flags.append("sh_hf_only")
    return flags


def slim(meta: dict) -> dict:
    """The metadata fields the label and the analysis need (the full row is ~25 KB)."""
    cal = (meta.get("metadata") or {}).get("calibration_estimate") or {}
    return {
        "pair_id": meta["pair_id"],
        "artifact": meta["artifact"],
        "processing_level": meta.get("processing_level"),
        "score": meta.get("estimated_quality_mean"),
        "category": meta.get("estimated_quality_category"),
        "description": meta.get("description"),
        "corpus": meta.get("corpus"),
        "domain": meta.get("domain"),
        "source_group": meta.get("source_group"),
        "reference_id": meta.get("reference_id"),
        "parameter_axis": cal.get("parameter_axis"),
        "parameter_value": cal.get("parameter_value"),
    }


def norm(text: str | None) -> str:
    return " ".join((text or "").split())


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_metadata(path, wanted: set[str] | None) -> dict[str, dict]:
    """pair_id -> slim row; with `wanted`, keep only those ids (streams the big train file once)."""
    out = {}
    for i, row in enumerate(read_jsonl(path), 1):
        if wanted is None or row["pair_id"] in wanted:
            out[row["pair_id"]] = slim(row)
        if i % 100_000 == 0:
            print(f"  metadata {i:,} rows read, {len(out):,} kept", file=sys.stderr)
    return out


def map_path(path: str, prefix_map: list[tuple[str, str]]) -> str:
    for old, new in prefix_map:
        if path.startswith(old):
            return new + path[len(old):]
    return path


def convert_row(cap: dict, meta: dict, prompt: str, prefix_map=()) -> tuple[dict, list[str]]:
    """Return (swift row, problems). Raises ValueError when the join itself is wrong."""
    ref, deg = cap["audios"]
    pid = meta["pair_id"]
    identity = meta["artifact"] == "none"
    if identity:
        if ref != deg:
            raise ValueError(f"{pid}: identity pair with two different audio files")
    elif pid not in deg:
        raise ValueError(f"{pid}: pair_id not in processed audio path {deg}")
    problems = []
    caption = cap["messages"][-1]["content"]
    if norm(caption) != norm(meta["description"]):
        problems.append("caption_differs_from_metadata")
    problems += caption_flags(meta["artifact"], caption)
    score = IDENTITY_SCORE if identity else meta["score"]
    if score is None:
        raise ValueError(f"{pid}: no estimated_quality_mean")
    label = rp.make_label(meta["artifact"], caption, score)
    row = {
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": label}],
        "audios": [map_path(ref, prefix_map), map_path(deg, prefix_map)],
    }
    return row, problems


def summarize(metas: list[dict]) -> dict:
    cells = defaultdict(list)
    for m in metas:
        score = IDENTITY_SCORE if m["artifact"] == "none" else m["score"]
        cells[(m["artifact"], m["processing_level"] or "-")].append(score)
    rows = {}
    for (art, lvl), v in sorted(cells.items()):
        rows[f"{art} {lvl}"] = {
            "n": len(v), "min": round(min(v), 2), "mean": round(sum(v) / len(v), 2), "max": round(max(v), 2),
            "distinct": len({round(x, 6) for x in v}),
        }
    labels = Counter(int(round(IDENTITY_SCORE if m["artifact"] == "none" else m["score"])) // 10 * 10 for m in metas)
    return {"cells": rows, "label_decades": {f"{k}-{k + 9}": labels[k] for k in sorted(labels)},
            "categories": dict(Counter(f'{m["artifact"]} {m["category"]}' for m in metas))}


def write_sample(path, metas, rows, flags, n, seed=0):
    """Stratified sample for the hand check: equal share per artifact, fixed and continuous levels mixed."""
    by_art = defaultdict(list)
    for i, m in enumerate(metas):
        by_art[m["artifact"]].append(i)
    rng = random.Random(seed)
    arts = sorted(by_art)
    per = {a: n // len(arts) + (1 if k < n % len(arts) else 0) for k, a in enumerate(arts)}
    picked = []
    for a in arts:
        picked += rng.sample(by_art[a], min(per[a], len(by_art[a])))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row", "pair_id", "artifact", "level", "parameter", "score", "category", "corpus", "flags",
                    "label", "reference", "processed", "ok (y/n)", "note"])
        for i in sorted(picked):
            m = metas[i]
            param = f'{m["parameter_axis"]}={m["parameter_value"]}' if m["parameter_axis"] else ""
            w.writerow([i, m["pair_id"], m["artifact"], m["processing_level"], param,
                        "" if m["score"] is None else round(m["score"], 1), m["category"], m["corpus"],
                        " ".join(flags[i]), rows[i]["messages"][1]["content"], *rows[i]["audios"], "", ""])
    return len(picked)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--caption", required=True, help="swift caption JSONL (audios + messages)")
    ap.add_argument("--metadata", required=True, help="metadata JSONL (keyed by pair_id)")
    ap.add_argument("--ids", help="pair_id per caption line; without it, metadata must be line-aligned")
    ap.add_argument("--out", required=True)
    ap.add_argument("--map-prefix", action="append", default=[], metavar="OLD=NEW",
                    help="rewrite audio path prefixes, e.g. for audio copied off nnn (repeatable)")
    ap.add_argument("--limit", type=int, help="convert only the first N caption rows (smoke test)")
    ap.add_argument("--sample-out", help="write a stratified hand-check CSV here")
    ap.add_argument("--sample-n", type=int, default=100)
    args = ap.parse_args()
    prefix_map = [tuple(p.split("=", 1)) for p in args.map_prefix]

    caps = list(read_jsonl(args.caption))[: args.limit]
    if args.ids:
        ids = [r["pair_id"] for r in read_jsonl(args.ids)][: len(caps)]
        if len(ids) != len(caps):
            sys.exit(f"{args.ids}: {len(ids)} ids for {len(caps)} caption rows")
        table = load_metadata(args.metadata, set(ids))
        missing = [p for p in ids if p not in table]
        if missing:
            sys.exit(f"{len(missing)} pair_ids missing from metadata, e.g. {missing[:3]}")
        metas = [table[p] for p in ids]
    else:
        metas = [slim(m) for m in read_jsonl(args.metadata)][: len(caps)]
        if len(metas) != len(caps):
            sys.exit(f"{args.metadata}: {len(metas)} rows for {len(caps)} caption rows")

    prompt = rp.build_prompt()
    out = Path(args.out)
    problems = Counter()
    rows = []
    flags_per_row = []
    with open(out, "w", encoding="utf-8") as fo, open(out.with_suffix(".meta.jsonl"), "w", encoding="utf-8") as fm:
        for cap, meta in zip(caps, metas):
            row, probs = convert_row(cap, meta, prompt, prefix_map)
            problems.update(probs)
            rows.append(row)
            flags_per_row.append(probs)
            side = {k: v for k, v in meta.items() if k != "description"}
            side["flags"] = probs
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
            fm.write(json.dumps(side, ensure_ascii=False) + "\n")

    summary = summarize(metas)
    by_art = defaultdict(Counter)
    for m, probs in zip(metas, flags_per_row):
        by_art[m["artifact"]].update(probs)
    summary.update(rows=len(rows), rubric=rp.RUBRIC_VERSION, problems=dict(problems),
                   flags_by_artifact={a: dict(c) for a, c in sorted(by_art.items()) if c},
                   artifacts=dict(Counter(m["artifact"] for m in metas)))
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    if args.sample_out:
        n = write_sample(args.sample_out, metas, rows, flags_per_row, args.sample_n)
        print(f"hand-check sample: {n} rows -> {args.sample_out}", file=sys.stderr)


if __name__ == "__main__":
    main()
