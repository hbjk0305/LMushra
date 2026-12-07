import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

_root = Path(__file__).resolve().parents[1] / "eval" / "rubric"
_spec = importlib.util.spec_from_file_location("make_rungs", _root / "make_rungs.py")
mr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mr)


def fake_metas(n_per_type=400, n_none=200):
    metas = []
    for art in mr.TYPES:
        for k in range(n_per_type):
            level = ["Q1", "Q2", "Q3", "Q4", "Q5", "continuous", "continuous", "continuous", "continuous", "continuous"][k % 10]
            corpus = "EARS" if k % 3 else "MAESTRO-v3"
            flags = ["sh_hf_only"] if art == "SH" and k % 7 == 0 else []
            metas.append({"pair_id": f"{art}{k}", "artifact": art, "processing_level": level, "corpus": corpus,
                          "reference_id": f"r{k}", "flags": flags})
    for k in range(n_none):
        m = {"pair_id": f"id{k % (n_none // 2)}", "artifact": "none", "processing_level": None,
             "corpus": "EARS", "reference_id": f"r{k}", "flags": []}
        metas.append(m)  # each identical pair appears twice, as in train.balanced
    return metas


def test_allocate_sums_and_is_proportional():
    out = mr.allocate(10, {"a": 1, "b": 1, "c": 2})
    assert sum(out.values()) == 10 and out["c"] == 5


def test_fill_moves_shortfall_to_strata_with_room():
    take = mr.fill(10, {"a": 1, "b": 1}, {"a": 2, "b": 100})
    assert take == {"a": 2, "b": 8}


def test_rungs_nested_clean_unique_and_mixed():
    metas = fake_metas()
    rungs, notes = mr.build_rungs(metas, [("R1", 200), ("R2", 600)])
    r1, r2 = rungs["R1"], rungs["R2"]
    assert len(r1) == 200 and len(r2) == 600 and set(r1) <= set(r2)
    for idx in (r1, r2):
        assert all(not metas[i]["flags"] for i in idx)
        assert len({metas[i]["pair_id"] for i in idx}) == len(idx)
    types = Counter(metas[i]["artifact"] for i in r2)
    assert types == {"LP": 135, "SH": 135, "UN": 135, "QN": 135, "none": 60}
    # flagged SH rows are dropped, but the SH level mix still follows the full data
    sh_levels = Counter(metas[i]["processing_level"] for i in r2 if metas[i]["artifact"] == "SH")
    assert abs(sh_levels["continuous"] - 135 / 2) <= 2
    assert notes == []


def test_empty_stratum_is_reported_and_backfilled():
    metas = fake_metas()
    for m in metas:
        if m["artifact"] == "LP" and m["processing_level"] == "Q1":
            m["flags"] = ["broken_grammar"]
    rungs, notes = mr.build_rungs(metas, [("R1", 200)])
    assert Counter(metas[i]["artifact"] for i in rungs["R1"])["LP"] == 45
    assert any(n.startswith("R1 LP ('Q1'") for n in notes)


def test_valid_half_takes_half_of_each_cell():
    metas = [{"artifact": a, "processing_level": lv} for a in ("LP", "SH") for lv in ("Q1", "Q2") for _ in range(4)]
    metas += [{"artifact": "none", "processing_level": None}] * 6
    half = mr.valid_half(metas)
    assert len(half) == 11
    assert Counter((metas[i]["artifact"], metas[i]["processing_level"]) for i in half)[("LP", "Q1")] == 2


def test_end_to_end(tmp_path):
    metas = fake_metas(100, 40)
    rows = [{"messages": [], "audios": [f"/ref/{m['reference_id']}.wav", f"/deg/{m['pair_id']}.wav"]} for m in metas]
    for name, ms, rs in [("train", metas, rows), ("valid", metas[:80], rows[:80])]:
        (tmp_path / f"{name}.rubric.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
        (tmp_path / f"{name}.rubric.meta.jsonl").write_text("".join(json.dumps(m) + "\n" for m in ms))
    argv = sys.argv
    sys.argv = ["make_rungs.py", "--train", str(tmp_path / "train.rubric.jsonl"), "--valid",
                str(tmp_path / "valid.rubric.jsonl"), "--out-dir", str(tmp_path / "rungs"),
                "--rung", "R1=50", "--rung", "R2=150"]
    try:
        mr.main()
    finally:
        sys.argv = argv
    out = tmp_path / "rungs"
    s = json.loads((out / "summary.json").read_text())
    assert s["R1"]["rows"] == 50 and s["R2"]["rows"] == 150 and s["R2"]["flagged"] == 0 and s["valid480"]["rows"] == 40
    r2 = [json.loads(line) for line in (out / "R2.jsonl").read_text().splitlines()]
    side = [json.loads(line) for line in (out / "R2.meta.jsonl").read_text().splitlines()]
    assert [r["audios"][1] for r in r2] == [f"/deg/{m['pair_id']}.wav" for m in side]
    audio = (out / "R2.audio.txt").read_text().splitlines()
    assert len(audio) == len(set(audio)) == s["R2"]["audio_files"]
