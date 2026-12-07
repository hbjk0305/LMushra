#!/usr/bin/env python3
"""Build nested training rungs and a fixed validation half from make_labels.py output (sprint LMR-3).

Sprint: https://claude.ai/artifact/Sn9juxKwWyow4Ti9ZL6b8G. Standard library only (runs on nnn next to the data).

Rungs (default R1 = 36k pairs ~100 h, R2 = 108k pairs ~300 h, R1 inside R2):
  - one row per pair_id (train.balanced repeats some pairs, identical pairs ~1.8x);
  - only rows with no caption flags (broken_grammar, sh_hf_only: see make_labels.py);
  - the type mix of train.balanced (22.5% each of LP/SH/UN/QN, 10% identical);
  - within a type, proportional to the full data's (processing level, corpus) strata, so the
    flags filter does not shift the level or corpus mix. A stratum short of clean rows gives its
    shortfall to the others (reported in the summary).
  Every stratum is shuffled once with a fixed seed and each rung takes a prefix, so R1 is inside R2.

Validation half: half of each (type, level) cell of the validation set (480 of 960), for the
in-training validation loss; the full 960 are still used for the end-of-run checks.

Outputs in --out-dir: R1.jsonl, R1.meta.jsonl, R1.audio.txt (unique audio paths, for LMR-4), the same
for R2 and valid480, and summary.json (counts by type, level and corpus).

  python3 make_rungs.py --train train.rubric.jsonl --valid valid.rubric.jsonl --out-dir rungs
"""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

TYPES = ("LP", "SH", "UN", "QN")
IDENTITY_SHARE = 0.10  # 43,420 / 434,200 in train.balanced


def read_meta(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def meta_path(rows_path):
    return Path(rows_path).with_suffix(".meta.jsonl")


def stratum(m):
    return (m["processing_level"] or "-", m["corpus"])


def allocate(total, weights):
    """Split `total` over keys in proportion to `weights` (largest remainder, ties by key)."""
    w = sum(weights.values())
    exact = {k: total * v / w for k, v in weights.items()}
    out = {k: int(x) for k, x in exact.items()}
    for k in sorted(exact, key=lambda k: (out[k] - exact[k], k))[: total - sum(out.values())]:
        out[k] += 1
    return out


def fill(total, weights, available):
    """allocate() capped at what each stratum has; shortfalls go to strata with room."""
    want = allocate(total, weights)
    take = {k: min(want[k], available.get(k, 0)) for k in want}
    short = total - sum(take.values())
    while short > 0:
        room = {k: weights[k] for k in weights if available.get(k, 0) > take[k]}
        if not room:
            raise ValueError(f"only {sum(take.values())} rows available for {total}")
        extra = allocate(short, room)
        for k, n in extra.items():
            add = min(n, available[k] - take[k])
            take[k] += add
            short -= add
    return take


def type_targets(size):
    n_none = round(size * IDENTITY_SHARE)
    per = allocate(size - n_none, {t: 1 for t in TYPES})
    return {**per, "none": n_none}


def build_rungs(metas, sizes, seed=0):
    """Return {rung name: [row index, ...]} with nested rungs (sizes ascending), plus shortfall notes."""
    first = {}  # pair_id -> first row index
    for i, m in enumerate(metas):
        first.setdefault(m["pair_id"], i)
    unique = [i for i in sorted(first.values())]
    weights = defaultdict(Counter)  # artifact -> stratum -> unique pairs in the full data
    pools = defaultdict(lambda: defaultdict(list))  # artifact -> stratum -> clean row indices
    for i in unique:
        m = metas[i]
        weights[m["artifact"]][stratum(m)] += 1
        if not m["flags"]:
            pools[m["artifact"]][stratum(m)].append(i)
    rng = random.Random(seed)
    for by_s in pools.values():
        for s in sorted(by_s):
            rng.shuffle(by_s[s])
    rungs, notes = {}, []
    for name, size in sizes:
        picked = []
        for art, n in type_targets(size).items():
            avail = {s: len(v) for s, v in pools[art].items()}
            take = fill(n, weights[art], avail)
            want = allocate(n, weights[art])
            notes += [f"{name} {art} {s}: {take[s]} of {want[s]} wanted (clean rows run out)"
                      for s in sorted(want) if take[s] < want[s]]
            for s, k in take.items():
                picked += pools[art][s][:k]
        rungs[name] = picked
    names = [n for n, _ in sizes]
    for small, big in zip(names, names[1:]):
        missing = set(rungs[small]) - set(rungs[big])
        if missing:  # a stratum can shrink when a larger rung redistributes differently; keep nesting strict
            rungs[big] = rungs[big] + sorted(missing)
            notes.append(f"{big}: {len(missing)} {small} rows added to keep {small} inside {big}")
    return rungs, notes


def valid_half(metas, seed=0):
    cells = defaultdict(list)
    for i, m in enumerate(metas):
        cells[(m["artifact"], m["processing_level"] or "-")].append(i)
    rng = random.Random(seed)
    take = allocate(len(metas) // 2, {c: len(v) for c, v in cells.items()})
    picked = []
    for c in sorted(cells):
        picked += rng.sample(cells[c], take[c])
    return sorted(picked)


def counts(metas, idx):
    sel = [metas[i] for i in idx]
    return {
        "rows": len(sel),
        "unique_pairs": len({m["pair_id"] for m in sel}),
        "unique_references": len({m["reference_id"] for m in sel}),
        "flagged": sum(bool(m["flags"]) for m in sel),
        "by_type": dict(sorted(Counter(m["artifact"] for m in sel).items())),
        "by_type_level": {f"{a} {lv}": n for (a, lv), n in sorted(
            Counter((m["artifact"], m["processing_level"] or "-") for m in sel).items())},
        "by_type_corpus": {f"{a} {c}": n for (a, c), n in sorted(
            Counter((m["artifact"], m["corpus"]) for m in sel).items())},
    }


def write_subset(rows_path, metas, idx, out_dir, name, seed=0):
    """Write the chosen rows (shuffled), their meta lines and the unique audio paths."""
    order = list(idx)
    random.Random(seed).shuffle(order)
    want = set(order)
    lines = {}
    with open(rows_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in want:
                lines[i] = line if line.endswith("\n") else line + "\n"
    audio = {}
    with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as fo, \
            open(out_dir / f"{name}.meta.jsonl", "w", encoding="utf-8") as fm:
        for i in order:
            fo.write(lines[i])
            fm.write(json.dumps({"row": i, **metas[i]}, ensure_ascii=False) + "\n")
            for a in json.loads(lines[i])["audios"]:
                audio.setdefault(a, None)
    (out_dir / f"{name}.audio.txt").write_text("".join(a + "\n" for a in audio), encoding="utf-8")
    return len(audio)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, help="make_labels.py output (with its .meta.jsonl beside it)")
    ap.add_argument("--valid", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--rung", action="append", metavar="NAME=PAIRS",
                    help="rung size, repeatable, smallest first (default R1=36000 R2=108000)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sizes = [(n, int(k)) for n, k in (r.split("=") for r in (args.rung or ["R1=36000", "R2=108000"]))]
    if [k for _, k in sizes] != sorted(k for _, k in sizes):
        sys.exit("--rung sizes must be given smallest first")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train = read_meta(meta_path(args.train))
    valid = read_meta(meta_path(args.valid))
    rungs, notes = build_rungs(train, sizes, args.seed)
    summary = {"seed": args.seed, "notes": notes}
    for name, idx in rungs.items():
        summary[name] = counts(train, idx)
        summary[name]["audio_files"] = write_subset(args.train, train, idx, args.out_dir, name, args.seed)
    half = valid_half(valid, args.seed)
    summary["valid480"] = counts(valid, half)
    summary["valid480"]["audio_files"] = write_subset(args.valid, valid, half, args.out_dir, "valid480", args.seed)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
