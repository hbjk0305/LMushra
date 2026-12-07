#!/usr/bin/env python3
"""Build audio-ablation request files from an ODAQ request file.

Run: python eval/odaq/make_ablation_requests.py eval/odaq/requests.local.enn.jsonl

Writes, next to the input:
  *_swapped.jsonl     the same pairs with the two clips in reverse order (degraded first,
                      presented as the reference). A model that hears the difference should
                      describe the second clip as better, not worse.
  *_mismatched.jsonl  each pair's reference replaced by the reference of a different ODAQ item
                      (the next item in sorted order), so the two clips have different content.
                      A model that listens should report a large, non-codec-like difference.
The prompt text is unchanged. Records keep their order, so line i matches line i of the input.
"""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("requests", type=Path)
    args = ap.parse_args()
    recs = [json.loads(l) for l in args.requests.open() if l.strip()]

    item_of = lambda rec: Path(rec["audios"][1]).parent.name
    items = sorted({item_of(r) for r in recs})
    ref_of = {item_of(r): r["audios"][0] for r in recs}
    other = {it: ref_of[items[(i + 1) % len(items)]] for i, it in enumerate(items)}

    stem = args.requests.name.removesuffix(".jsonl")
    for tag, change in (
        ("swapped", lambda r: [r["audios"][1], r["audios"][0]]),
        ("mismatched", lambda r: [other[item_of(r)], r["audios"][1]]),
    ):
        out = args.requests.with_name(f"{stem}_{tag}.jsonl")
        with out.open("w") as f:
            for r in recs:
                f.write(json.dumps({**r, "audios": change(r)}) + "\n")
        print(out)


if __name__ == "__main__":
    main()
