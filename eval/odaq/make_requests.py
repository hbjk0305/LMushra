#!/usr/bin/env python3
"""Point the ODAQ requests at your local copy of the ODAQ listening test.

Run: python eval/odaq/make_requests.py --odaq-root /path/to/ODAQ_listening_test

Rewrites the audio paths in eval/odaq/requests.jsonl to ODAQ_ROOT/ITEM/FILE.wav
and writes eval/odaq/requests.local.jsonl. Fails if any audio file is missing.
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--odaq-root", type=Path, required=True, help="Folder with the item folders and ODAQ_results.csv")
    ap.add_argument("--requests", type=Path, default=HERE / "requests.jsonl")
    ap.add_argument("-o", "--output", type=Path, default=HERE / "requests.local.jsonl")
    args = ap.parse_args()

    root = args.odaq_root.resolve()
    records = [json.loads(line) for line in args.requests.open() if line.strip()]
    for record in records:
        record["audios"] = [str(root.joinpath(*Path(a).parts[-2:])) for a in record["audios"]]
    missing = sorted({a for r in records for a in r["audios"] if not Path(a).is_file()})
    if missing:
        raise SystemExit(f"{len(missing)} audio files not found, e.g. {missing[0]}")
    with args.output.open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    print(args.output, len(records))


if __name__ == "__main__":
    main()
