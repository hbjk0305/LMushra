#!/usr/bin/env python3
"""Rubric prompt, label format and output parser shared by training, inference and evaluation.

Plan: https://claude.ai/artifact/6BRCr6sXFo966EiFn8SRYz (step 1).
Every stage must import from here so the prompt, the JSON field order and the allowed values
stay identical between training labels, constrained decoding and the scorer.

  python eval/rubric/prompt.py               # print the full user prompt
  python eval/rubric/prompt.py --schema      # print the JSON schema for constrained decoding
"""

import argparse
import json
import re
from pathlib import Path

RUBRIC_VERSION = "mushra_v1"
RUBRIC_PATH = Path(__file__).with_name(f"{RUBRIC_VERSION}.txt")

# v1 leaves PE and TM out (plan decision log, 2026-12-01).
TYPES = ("LP", "SH", "UN", "QN", "none")
FIELDS = ("degradation_type", "description", "mushra_score")
# An identical pair is answered correctly when the type is "none" and the score is in the
# rubric's Excellent band. Report it together with the false-"none" rate on processed pairs,
# since a model that always answers "none" gets every identical pair right.
IDENTICAL_MIN_SCORE = 80

AUDIO_HEADER = "Reference audio (original): <audio>\nProcessed audio: <audio>\n"

INSTRUCTIONS = """\
Answer with one JSON object and nothing else. Use these fields in this order:
"degradation_type": one of {types}.
"description": one or two sentences on what the processing changed, comparing the processed audio with the reference. Describe only audible processing changes; do not transcribe speech or describe the musical content.
"mushra_score": an integer from 0 to 100 that follows the rubric."""

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "degradation_type": {"type": "string", "enum": list(TYPES)},
        "description": {"type": "string", "minLength": 1, "maxLength": 600},
        "mushra_score": {"type": "integer", "minimum": 0, "maximum": 100},
    },
    "required": list(FIELDS),
    "additionalProperties": False,
}


def load_rubric(path: Path = RUBRIC_PATH) -> str:
    return path.read_text(encoding="utf-8").strip()


def build_prompt(rubric: str | None = None) -> str:
    """User turn: two <audio> placeholders, the rubric, then the output instructions."""
    rubric = load_rubric() if rubric is None else rubric
    types = ", ".join(f'"{t}"' for t in TYPES)
    return f"{AUDIO_HEADER}\n{rubric}\n\n{INSTRUCTIONS.format(types=types)}"


def make_label(degradation_type: str, description: str, mushra_score: float) -> str:
    """Assistant turn for training: compact JSON, fields in FIELDS order, score rounded."""
    if degradation_type not in TYPES:
        raise ValueError(f"unknown degradation_type {degradation_type!r}; expected one of {TYPES}")
    score = int(round(float(mushra_score)))
    if not 0 <= score <= 100:
        raise ValueError(f"mushra_score {mushra_score} outside 0-100")
    description = " ".join(description.split())
    if not description:
        raise ValueError("empty description")
    obj = {"degradation_type": degradation_type, "description": description, "mushra_score": score}
    return json.dumps(obj, ensure_ascii=False, separators=(", ", ": "))


def says_identical(degradation_type, mushra_score) -> bool:
    """True when an answer counts as 'no difference' (type none and score >= IDENTICAL_MIN_SCORE)."""
    try:
        return degradation_type == "none" and float(mushra_score) >= IDENTICAL_MIN_SCORE
    except (TypeError, ValueError):
        return False


def parse_response(text: str) -> dict | None:
    """Parse a model response; None unless it is one valid object matching JSON_SCHEMA.

    Takes the first {...} span, so a stray prefix such as ```json is tolerated, but any
    missing field, wrong type, unknown type label or out-of-range score returns None
    (counted as a parse failure in evaluation).
    """
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or set(obj) != set(FIELDS):
        return None
    score = obj["mushra_score"]
    if isinstance(score, bool) or not isinstance(score, int) or not 0 <= score <= 100:
        return None
    if obj["degradation_type"] not in TYPES:
        return None
    if not isinstance(obj["description"], str) or not obj["description"].strip():
        return None
    return obj


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--schema", action="store_true", help="print the JSON schema instead of the prompt")
    args = ap.parse_args()
    print(json.dumps(JSON_SCHEMA, indent=2) if args.schema else build_prompt())


if __name__ == "__main__":
    main()
