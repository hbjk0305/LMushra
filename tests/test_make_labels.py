import importlib.util
import json
from pathlib import Path

import pytest

_root = Path(__file__).resolve().parents[1] / "eval" / "rubric"
_spec = importlib.util.spec_from_file_location("make_labels", _root / "make_labels.py")
ml = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ml)

OLD_PROMPT = "Reference audio (original): <audio>\nDegraded audio (processed counterpart): <audio>\n\nDo not invent MUSHRA ratings."


def cap(ref, deg, text):
    return {"audios": [ref, deg], "messages": [{"role": "user", "content": OLD_PROMPT},
                                                {"role": "assistant", "content": text}]}


def meta(pid, artifact, score, desc, level="Q3"):
    return {"pair_id": pid, "artifact": artifact, "processing_level": level, "score": score, "category": "Good",
            "description": desc, "corpus": "EARS", "domain": "speech", "source_group": "g", "reference_id": "r",
            "parameter_axis": "cutoff_hz", "parameter_value": 9000.0}


def test_changed_pair_gets_rubric_prompt_and_json_label():
    row, problems = ml.convert_row(cap("/a/ref.wav", "/a/abc123/degraded.wav", "Duller."),
                                   meta("abc123", "LP", 55.51, "Duller."), ml.rp.build_prompt())
    assert problems == []
    user, assistant = row["messages"]
    assert user["content"] == ml.rp.build_prompt() and "MUSHRA ratings" not in user["content"].split("\n")[-1]
    assert user["content"].count("<audio>") == 2
    assert json.loads(assistant["content"]) == {"degradation_type": "LP", "description": "Duller.", "mushra_score": 56}
    assert ml.rp.parse_response(assistant["content"]) is not None


def test_identity_pair_scores_100():
    row, _ = ml.convert_row(cap("/a/ref.wav", "/a/ref.wav", "The processed audio is identical to the reference."),
                            meta("id1", "none", None, "The processed audio is identical to the reference.", None),
                            ml.rp.build_prompt())
    assert json.loads(row["messages"][1]["content"])["mushra_score"] == 100
    assert json.loads(row["messages"][1]["content"])["degradation_type"] == "none"


def test_wrong_join_is_an_error():
    with pytest.raises(ValueError):
        ml.convert_row(cap("/a/ref.wav", "/a/zzz/degraded.wav", "x"), meta("abc123", "LP", 50, "x"), "p")
    with pytest.raises(ValueError):
        ml.convert_row(cap("/a/ref.wav", "/a/other.wav", "x"), meta("id1", "none", None, "x", None), "p")


def test_caption_mismatch_is_flagged_and_path_prefix_rewritten():
    row, problems = ml.convert_row(cap("/scratch/t/ref.wav", "/scratch/t/abc123/degraded.wav", "Duller."),
                                   meta("abc123", "SH", 70, "Something else."), "p",
                                   [("/scratch/t/", "/data/x/")])
    assert problems == ["caption_differs_from_metadata"]
    assert row["audios"] == ["/data/x/ref.wav", "/data/x/abc123/degraded.wav"]


def test_end_to_end_with_ids_file(tmp_path):
    caps = [cap("/r.wav", "/p1/degraded.wav", "A."), cap("/r.wav", "/r.wav", "Same.")]
    def raw(pid, artifact, score, desc, level):  # Tingyu's metadata row format
        return {"pair_id": pid, "artifact": artifact, "processing_level": level, "estimated_quality_mean": score,
                "estimated_quality_category": None, "description": desc, "corpus": "EARS",
                "metadata": {"calibration_estimate": {"parameter_axis": "crossover_hz", "parameter_value": 7000.0}}}

    metas = [raw("p1", "UN", 67.9, "A.", "Q3"), raw("id9", "none", 100, "Same.", None), raw("unused", "QN", 30, "B.", "Q1")]
    for name, rows in [("cap.jsonl", caps), ("meta.jsonl", metas),
                       ("ids.jsonl", [{"pair_id": "p1"}, {"pair_id": "id9"}])]:
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    import sys
    argv = sys.argv
    sys.argv = ["make_labels.py", "--caption", str(tmp_path / "cap.jsonl"), "--metadata", str(tmp_path / "meta.jsonl"),
                "--ids", str(tmp_path / "ids.jsonl"), "--out", str(tmp_path / "out.jsonl"),
                "--sample-out", str(tmp_path / "s.csv"), "--sample-n", "2"]
    try:
        ml.main()
    finally:
        sys.argv = argv
    out = [json.loads(l) for l in (tmp_path / "out.jsonl").read_text().splitlines()]
    side = [json.loads(l) for l in (tmp_path / "out.meta.jsonl").read_text().splitlines()]
    assert [json.loads(r["messages"][1]["content"])["mushra_score"] for r in out] == [68, 100]
    assert [s["pair_id"] for s in side] == ["p1", "id9"]
    summary = json.loads((tmp_path / "out.summary.json").read_text())
    assert summary["rows"] == 2 and summary["problems"] == {}
    assert len((tmp_path / "s.csv").read_text().splitlines()) == 3


@pytest.mark.parametrize("artifact,caption,flags", [
    ("QN", "The processed audio has a noisier character, with a but limited impact on clarity.", ["broken_grammar"]),
    ("QN", "The processed audio shows a increase in background texture.", ["broken_grammar"]),
    ("LP", "A reduction in high-frequency content, with a more effect in the top band.", ["broken_grammar"]),
    ("UN", "The processed audio has a less distinct tonal character.", []),
    ("LP", "A reduction in high-frequency content, with a more muffled sound.", []),
    ("SH", "The processed audio shows a reduction in brightness compared to the reference.", ["sh_hf_only"]),
    ("SH", "Selected upper bands are removed, leaving gaps among the retained frequencies.", []),
    ("LP", "The processed audio shows a reduction in brightness compared to the reference.", []),
    ("SH", "A reduction in high-frequency energy, with some spectral regions missing or weakened.", []),
    ("SH", "A reduction in clarity and brightness, likely due to the absence of certain bands.", []),
])
def test_caption_flags(artifact, caption, flags):
    assert ml.caption_flags(artifact, caption) == flags
