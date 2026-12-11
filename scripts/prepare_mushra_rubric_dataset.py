"""Convert the mixed development caption manifests to rubric SFT rows."""

import argparse
import json
import re
from pathlib import Path
from random import Random


SETTING = re.compile(r"\b(?:cut[ -]?offs?|\d+(?:\.\d+)?\s*(?:hz|khz|db|bits?))\b", re.IGNORECASE)
FALLBACK_DESCRIPTIONS = {
    "LP": "The processed audio sounds duller, with less high-frequency detail than the reference.",
    "SH": "The processed audio has a hollow, changing timbre compared with the reference.",
    "UN": "Upper tones sound rougher and less defined in the processed audio than in the reference.",
    "QN": "The processed audio has a grainy noise that varies with the signal.",
    "none": "The processed audio sounds identical to the reference.",
}


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        yield from map(json.loads, source)


def load_metadata(path, key):
    indexed = {}
    for row in read_rows(path):
        pair = row["v2_pair"]
        audios = pair.get("audios")
        if audios is None:
            paths = pair["audio_paths"]
            audios = [paths["reference"], paths["degraded"]]
        index = row[key]
        if index in indexed:
            raise ValueError(f"{path}: duplicate {key} {index}")
        indexed[index] = (audios, row["estimated_quality_mean"], row["artifact"])
    return indexed


def convert_row(row, metadata, prompt):
    expected_audios, severity, degradation_type = metadata
    if row["audios"] != expected_audios:
        raise ValueError("audio paths differ from the matched metadata")
    if type(severity) not in (float, int) or not 0 <= severity <= 100:
        raise ValueError(f"invalid quality score: {severity!r}")
    if degradation_type not in FALLBACK_DESCRIPTIONS or (degradation_type == "none" and severity < 90):
        raise ValueError(f"invalid degradation type for score {severity}: {degradation_type!r}")
    description = row["messages"][-1]["content"].strip()
    if not description or SETTING.search(description):
        description = FALLBACK_DESCRIPTIONS[degradation_type]
    target = {
        "severity": int(severity),
        "degradation_type": degradation_type,
        "description": description,
    }
    return {
        "audios": expected_audios,
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False, allow_nan=False)},
        ],
    }


def prepare(source, output, train_part=None):
    prompt = Path(__file__).with_name("mushra_rubric.txt").read_text(encoding="utf-8").strip()
    output.mkdir(parents=True, exist_ok=True)
    for split, filename, key in (
        ("train", "train.balanced.jsonl", "pair_id"),
        ("valid", "valid.caption.jsonl", "caption_row"),
    ):
        metadata = load_metadata(source / f"{split}.metadata.jsonl", key)
        captions = read_rows(source / filename)
        if split == "train":
            ids_path = source / "train.balanced.ids.jsonl"
            ids = (row["pair_id"] for row in read_rows(ids_path))
            rows = zip(captions, ids, strict=True)
            if train_part is not None:
                with ids_path.open("rb") as ids_file:
                    size = sum(1 for _ in ids_file)
                if size < 2:
                    raise ValueError("at least two training rows are required to split the dataset")
                projector_rows = set(Random(42).sample(range(size), size * 70 // 100))
                rows = (
                    (row, index) for position, (row, index) in enumerate(rows)
                    if (position in projector_rows) == (train_part == 1)
                )
        else:
            rows = ((row, index) for index, row in enumerate(captions))
        destination = output / f"{split}.jsonl"
        temporary = destination.with_suffix(".jsonl.tmp")
        count = 0
        with temporary.open("w", encoding="utf-8") as target:
            for count, (row, index) in enumerate(rows, start=1):
                try:
                    converted = convert_row(row, metadata[index], prompt)
                except (ValueError, KeyError) as error:
                    raise ValueError(f"{filename} row {count}: {error}") from error
                target.write(json.dumps(converted, ensure_ascii=False) + "\n")
        if not count:
            raise ValueError(f"{filename} is empty")
        temporary.replace(destination)
        print(f"{split}: wrote {count:,} examples to {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing the mixed_dev_v1 manifests")
    parser.add_argument("output", type=Path, help="Directory for the generated train.jsonl and valid.jsonl")
    parser.add_argument("--train-part", type=int, choices=(1, 2), help="Select the projector or LoRA training partition")
    args = parser.parse_args()
    prepare(args.source, args.output, args.train_part)
