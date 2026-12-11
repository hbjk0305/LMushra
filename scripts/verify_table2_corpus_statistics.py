#!/usr/bin/env python3
"""Audit manuscript Table 2 and the final mixed-development curated V2 release."""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

from json import loads

PRODUCTION = Path("/scratch/tingyup2/projects/AudioLM/production")
CHECKPOINT = PRODUCTION / "phase1_real_speech_music_v1/manifests/checkpoint_1000000"
CURATED = PRODUCTION / "phase1_real_speech_music_v2_curated_half_v1/mixed_dev_v1"
# Release labels, printed labels, manuscript clips and pairs.
CORPORA = {
    "AISHELL-3": ("AISHELL-3", 47, 1859),
    "EARS": ("EARS", 14072, 417495),
    "HiFiTTS-clean": ("HiFiTTS-clean", 2630, 105200),
    "VCTK-0.92": ("VCTK 0.92", 140, 5247),
    "GuitarSet": ("GuitarSet", 912, 36472),
    "MAESTRO-v3": ("MAESTRO v3", 11485, 424608),
    "VocalSet-ordinary": ("VocalSet (ordinary)", 228, 9119),
}
MANUSCRIPT = {key: list(values[1:]) for key, values in CORPORA.items()}
MANUSCRIPT["Total"] = [29514, 1000000]
EFFECTS = {"LP", "SH", "UN", "QN"}
# Pinned before this audit in recipes/production/phase1_real_speech_music_v2/configs/input_lock.json.
V1_LOCK = {
    "train.metadata.jsonl": "e7cdbf746b7fd900b2bfdad7973de0c390183adc4df7eb1c4d0f8db497a3fe4f",
    "valid.metadata.jsonl": "116bab1d44759e34c7eeb272a48647f4a9bec8efd86ead70e4d491145be8f382",
    "validation.json": "573bb4d38c1ca83e7686455ef37dcbae845bb2448dfeffed74b032ddbfac1e07",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def stream(path, receipts):
    """Hash exactly the bytes parsed and reject files changed during the scan."""
    digest = hashlib.sha256()
    size = count = 0
    before = path.stat()
    with path.open("rb") as src:
        for raw in src:
            digest.update(raw)
            size += len(raw)
            count += 1
            yield raw
    after = path.stat()
    require((before.st_ino, before.st_mtime_ns, before.st_size) ==
            (after.st_ino, after.st_mtime_ns, size), f"input changed: {path}")
    receipts[path.name] = dict(rows=count, bytes=size, sha256=digest.hexdigest())


def tally_v1(folder):
    files = {}
    by_ref = {}
    by_id = {}
    pairs = defaultdict(Counter)
    refs = defaultdict(set)
    physical_rows = Counter()
    duplicates = 0
    for split in ("train", "valid"):
        for raw in stream(folder / f"{split}.metadata.jsonl", files):
            row = loads(raw)
            m = row["metadata"]
            corpus = m["source"]["source_provenance"]["dataset"]
            ref = m["audio"]["reference"]["sha256"]
            pid = row["sample_id"]
            paths = row["audio_paths"]
            require(corpus in CORPORA and re.fullmatch(r"[a-f0-9]{64}", ref), f"bad source: {pid}")
            require(Path(paths["reference"]).stem == ref and
                    Path(paths["degraded"]).parent.name == pid and m["sample_id"] == pid,
                    f"incorrect audio ID join: {pid}")
            require(row["training_split"] == split and row["audio_roles"] == ["reference", "degraded"]
                    and m["degradation"]["artifact_type"] in EFFECTS
                    and row["production_validation"]["audio_verified_at_write"]
                    and m["audio"]["degraded"]["sha256"] != ref, f"invalid accepted pair: {pid}")
            physical_rows[split] += 1
            require(by_ref.setdefault(ref, corpus) == corpus, f"cross-corpus reference: {ref}")
            if pid in by_id:
                require(by_id[pid] == (corpus, ref, split), f"conflicting pair ID: {pid}")
                duplicates += 1
                continue
            by_id[pid] = (corpus, ref, split)
            pairs[corpus][split] += 1
            refs[corpus, split].add(ref)

    validation_path = folder / "validation.json"
    raw = validation_path.read_bytes()
    validation = json.loads(raw)
    require(dict(physical_rows) == validation["split_counts"], "checkpoint split counts disagree")
    files[validation_path.name] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    require(validation["valid"] and validation["checkpoint"] == 1000000, "checkpoint not accepted")
    for name, expected in V1_LOCK.items():
        require(files[name]["sha256"] == expected, f"original checkpoint checksum mismatch: {name}")
    result = {}
    for corpus in CORPORA:
        a, b = refs[corpus, "train"], refs[corpus, "valid"]
        result[corpus] = dict(reference_clips=len(a | b), degraded_pairs=sum(pairs[corpus].values()),
                              train_refs=len(a), valid_refs=len(b), train_pairs=pairs[corpus]["train"],
                              valid_pairs=pairs[corpus]["valid"], references_in_both_splits=len(a & b))
    result["Total"] = {k: sum(row[k] for row in result.values()) for k in result[next(iter(CORPORA))]}
    require(result["Total"]["reference_clips"] == len(by_ref) and
            result["Total"]["degraded_pairs"] == len(by_id), "non-additive totals")
    comparison = {}
    for corpus, (nref, npair) in MANUSCRIPT.items():
        measured = result[corpus]
        comparison[corpus] = dict(expected_reference_clips=nref, expected_degraded_pairs=npair,
                                  reference_difference=measured["reference_clips"] - nref,
                                  pair_difference=measured["degraded_pairs"] - npair)
    return dict(directory=str(folder), files=files, counts=result, manuscript_comparison=comparison,
                exact_match=all(v["reference_difference"] == v["pair_difference"] == 0
                                for v in comparison.values()),
                duplicate_pair_rows=duplicates, physical_metadata_rows=dict(physical_rows),
                matches_preexisting_input_lock=True)


def parallel_rows(folder, names, files):
    for row in zip_longest(*(stream(folder / name, files) for name in names)):
        require(None not in row, f"unequal row counts: {names}")
        yield row


def tally_curated(folder):
    files = {}
    pairs = {}
    seen_balanced = set()
    refs = defaultdict(set)
    counts = defaultdict(Counter)
    for split in ("train", "valid"):
        names = (f"{split}.caption.jsonl", f"{split}.metadata.jsonl")
        for ordinal, (caption, meta) in enumerate(parallel_rows(folder, names, files)):
            m, row = loads(meta), loads(caption)
            corpus, pid, ref, art = m["corpus"], m["pair_id"], m["reference_id"], m["artifact"]
            require(corpus in CORPORA and art in EFFECTS | {"none"}, f"bad corpus/artifact: {pid}")
            require(pid not in pairs and (m["caption_split"], m["caption_row"]) == (split, ordinal),
                    f"duplicate ID or split mismatch: {pid}")
            r, p = row["audios"]
            require(Path(r).stem == ref and ((r == p) == (art == "none"))
                    and (art == "none" or Path(p).parent.name == pid)
                    and row["audios"] == m["curated_sidecar"]["audios"]
                    and row["messages"][-1]["content"] == m["description"], f"caption/metadata mismatch: {pid}")
            pairs[pid] = (corpus, art, split, hashlib.sha256(caption).digest())
            refs[corpus, split].add(ref)
            counts[corpus][split] += 1
            counts[corpus][split + "_identities"] += int(art == "none")
    for raw, ids in parallel_rows(folder, ("train.balanced.jsonl", "train.balanced.ids.jsonl"), files):
        pid = loads(ids)["pair_id"]
        corpus, art, split, digest = pairs[pid]
        require(split == "train" and hashlib.sha256(raw).digest() == digest, f"balanced join failed: {pid}")
        seen_balanced.add(pid)
        counts[corpus]["balanced"] += 1
        counts[corpus]["balanced_identities"] += int(art == "none")
    require(seen_balanced == {i for i, v in pairs.items() if v[2] == "train"}, "balanced ID coverage")
    sums = folder / "SHA256SUMS"
    source = sums.read_bytes()
    lock = {line.split(maxsplit=1)[1].strip().lstrip("*"): line.split()[0]
            for line in source.decode().splitlines() if line.strip()}
    for name, receipt in files.items():
        require(receipt["sha256"] == lock[name], f"release checksum mismatch: {name}")
    files[sums.name] = dict(bytes=len(source), sha256=hashlib.sha256(source).hexdigest())
    result = {}
    for corpus in CORPORA:
        c = counts[corpus]
        result[corpus] = dict(unique_training_pairs=c["train"], balanced_training_rows=c["balanced"],
                              validation_pairs=c["valid"], unique_training_identity_pairs=c["train_identities"],
                              balanced_training_identity_rows=c["balanced_identities"],
                              validation_identity_pairs=c["valid_identities"],
                              unique_degraded_training_pairs=c["train"] - c["train_identities"],
                              degraded_balanced_training_rows=c["balanced"] - c["balanced_identities"],
                              degraded_validation_pairs=c["valid"] - c["valid_identities"],
                              unique_training_reference_clips=len(refs[corpus, "train"]),
                              unique_validation_reference_clips=len(refs[corpus, "valid"]))
    result["Total"] = {k: sum(row[k] for row in result.values()) for k in result[next(iter(CORPORA))]}
    train_refs = set().union(*(refs[corpus, "train"] for corpus in CORPORA))
    valid_refs = set().union(*(refs[corpus, "valid"] for corpus in CORPORA))
    require(train_refs.isdisjoint(valid_refs) and
            len(train_refs) == result["Total"]["unique_training_reference_clips"] and
            len(valid_refs) == result["Total"]["unique_validation_reference_clips"],
            "cross-split or cross-corpus curated reference overlap")
    return dict(directory=str(folder), files=files, counts=result,
                balanced_repeated_exposures=result["Total"]["balanced_training_rows"] - len(seen_balanced))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--curated", type=Path, default=CURATED)
    args = parser.parse_args()
    receipt = dict(
        schema="lmushra.table2-corpus-statistics.v1",
        corpus_display_names={key: value[0] for key, value in CORPORA.items()},
        definitions={
            "original_reference": "Distinct metadata.audio.reference.sha256 of the saved reference WAV across both accepted splits. Checked against reference path stem. No audio decoding or rehashing.",
            "original_pair": "Distinct sample_id of accepted LP/SH/UN/QN pairs across both metadata manifests. Paths verified from metadata. No shard enumeration.",
            "curated": "Final full V2 mixed_dev_v1. Unique train and validation count pair IDs including deliberate identities. Balanced train counts sampled rows including repetitions; ID sidecar joined back to exact unique caption row bytes.",
        },
        original=tally_v1(args.checkpoint),
        curated=tally_curated(args.curated),
        reproduce="python3 scripts/verify_table2_corpus_statistics.py",
        original_hash_provenance="https://github.com/hbjk0305/LMushra/blob/e554eea9d94010a8ead30f88573123df4e5f4ae4/recipes/production/phase1_real_speech_music_v2/configs/input_lock.json",
    )
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
