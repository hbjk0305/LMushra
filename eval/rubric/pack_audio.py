#!/usr/bin/env python3
"""Stream rung audio as a tar of 32-bit float WAVs, for copying it off nnn (sprint LMR-4).

Tingyu's WAVs are 64-bit float (IEEE format 3), 44.1 kHz mono, 3.5 MB per 10 s. The DAC/EnCodec plugins load
audio as float32, so float32 WAVs are exact for training at half the size. Standard library only.

  pack: read paths (one per line) on stdin, write a tar stream to stdout; each member is the path relative to
        --root, and a manifest line "relpath<TAB>sha256 of the float32 sample bytes" goes to --manifest.
  check: re-hash the sample bytes of files under a directory and compare with a manifest.

  ssh nnn 'python3 pack_audio.py pack --root R --manifest m.tsv < R1.audio.txt' | ssh mnn 'tar -x -C DEST'
  python3 pack_audio.py check --dir DEST --manifest m.tsv [--sample 0.01]
"""

import argparse
import array
import hashlib
import io
import random
import struct
import sys
import tarfile
from pathlib import Path

assert sys.byteorder == "little"


def read_wav(data: bytes):
    """Return (channels, sample_rate, bits, format, sample bytes) for a RIFF/WAVE file."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    i, fmt, samples = 12, None, None
    while i + 8 <= len(data):
        cid, n = data[i:i + 4], struct.unpack("<I", data[i + 4:i + 8])[0]
        body = data[i + 8:i + 8 + n]
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
        elif cid == b"data":
            samples = body
        i += 8 + n + (n % 2)
    if fmt is None or samples is None:
        raise ValueError("missing fmt or data chunk")
    tag, channels, rate, _, _, bits = fmt
    if tag == 0xFFFE:  # WAVE_FORMAT_EXTENSIBLE: the real format is in the subformat GUID
        raise ValueError("extensible WAV not supported")
    return channels, rate, bits, tag, samples


def float32_wav(channels: int, rate: int, samples32: bytes) -> bytes:
    frames = len(samples32) // (4 * channels)
    fmt = struct.pack("<HHIIHH", 3, channels, rate, rate * channels * 4, channels * 4, 32)
    body = (b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
            + b"fact" + struct.pack("<II", 4, frames)
            + b"data" + struct.pack("<I", len(samples32)) + samples32)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def to_float32(data: bytes) -> tuple[bytes, bytes]:
    """(float32 WAV bytes, float32 sample bytes) from a float64 or float32 WAV."""
    channels, rate, bits, tag, samples = read_wav(data)
    if tag != 3 or bits not in (32, 64):
        raise ValueError(f"expected IEEE float audio, got format {tag} with {bits} bits")
    if bits == 64:
        samples = array.array("f", array.array("d", samples)).tobytes()
    return float32_wav(channels, rate, samples), samples


def pack(args):
    root = Path(args.root)
    out = tarfile.open(fileobj=sys.stdout.buffer, mode="w|")
    with open(args.manifest, "a", encoding="utf-8") as man:
        for n, line in enumerate(sys.stdin, 1):
            src = Path(line.strip())
            if not line.strip():
                continue
            wav, samples = to_float32(src.read_bytes())
            rel = src.relative_to(root).as_posix()
            info = tarfile.TarInfo(rel)
            info.size, info.mode, info.mtime = len(wav), 0o600, int(src.stat().st_mtime)
            out.addfile(info, io.BytesIO(wav))
            man.write(f"{rel}\t{hashlib.sha256(samples).hexdigest()}\n")
            if n % 2000 == 0:
                man.flush()
                print(f"  {n:,} files", file=sys.stderr, flush=True)
    out.close()


def check(args):
    expected = dict(line.rstrip("\n").split("\t") for line in open(args.manifest, encoding="utf-8") if line.strip())
    names = sorted(expected)
    if args.sample < 1:
        names = random.Random(0).sample(names, max(1, round(len(names) * args.sample)))
    bad = []
    for rel in names:
        path = Path(args.dir) / rel
        try:
            _, _, bits, _, samples = read_wav(path.read_bytes())
            ok = bits == 32 and hashlib.sha256(samples).hexdigest() == expected[rel]
        except (OSError, ValueError):
            ok = False
        if not ok:
            bad.append(rel)
    print(f"{len(names) - len(bad)}/{len(names)} files match ({len(expected)} in manifest)")
    for rel in bad[:10]:
        print("  mismatch or missing:", rel)
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--root", required=True, help="strip this prefix from member names")
    p.add_argument("--manifest", required=True, help="append relpath<TAB>sha256 lines here")
    c = sub.add_parser("check")
    c.add_argument("--dir", required=True)
    c.add_argument("--manifest", required=True)
    c.add_argument("--sample", type=float, default=1.0, help="fraction of files to check")
    args = ap.parse_args()
    pack(args) if args.cmd == "pack" else check(args)


if __name__ == "__main__":
    main()
