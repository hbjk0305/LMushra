import importlib.util
import json
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "rubric_prompt", Path(__file__).resolve().parents[1] / "eval" / "rubric" / "prompt.py"
)
rp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rp)


def test_prompt_has_two_audio_tags_and_rubric():
    prompt = rp.build_prompt()
    assert prompt.count("<audio>") == 2
    assert "80-100 Excellent" in prompt and "0-19 Bad" in prompt
    for t in rp.TYPES:
        assert f'"{t}"' in prompt
    assert "PE" not in rp.TYPES and "TM" not in rp.TYPES


def test_label_roundtrips_through_parser():
    label = rp.make_label("LP", "  The processed audio\nis duller. ", 55.51)
    assert list(json.loads(label)) == list(rp.FIELDS)
    assert rp.parse_response(label) == {
        "degradation_type": "LP", "description": "The processed audio is duller.", "mushra_score": 56,
    }


@pytest.mark.parametrize("text", [
    "no json here",
    '{"degradation_type": "PE", "description": "x", "mushra_score": 50}',
    '{"degradation_type": "LP", "description": "x", "mushra_score": 101}',
    '{"degradation_type": "LP", "description": "x", "mushra_score": 50.5}',
    '{"degradation_type": "LP", "description": "", "mushra_score": 50}',
    '{"degradation_type": "LP", "description": "x"}',
    '{"degradation_type": "LP", "description": "x", "mushra_score": 50, "extra": 1}',
])
def test_parser_rejects_invalid(text):
    assert rp.parse_response(text) is None


def test_parser_tolerates_code_fence():
    text = '```json\n{"degradation_type": "none", "description": "No audible difference.", "mushra_score": 98}\n```'
    assert rp.parse_response(text)["mushra_score"] == 98


def test_make_label_rejects_bad_input():
    with pytest.raises(ValueError):
        rp.make_label("TM", "x", 50)
    with pytest.raises(ValueError):
        rp.make_label("LP", "x", 120)


@pytest.mark.parametrize("dtype,score,expected", [
    ("none", 100, True), ("none", 80, True), ("none", 80.0, True),
    ("none", 79, False), ("UN", 100, False), (None, None, False), ("none", None, False), ("none", float("nan"), False),
])
def test_says_identical(dtype, score, expected):
    assert rp.says_identical(dtype, score) is expected
