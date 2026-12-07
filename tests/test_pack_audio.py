import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

_path = Path(__file__).resolve().parents[1] / "eval" / "rubric" / "pack_audio.py"
_spec = importlib.util.spec_from_file_location("pack_audio", _path)
pa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pa)


def test_float64_to_float32_matches_what_the_loader_sees(tmp_path):
    x = np.random.default_rng(0).uniform(-1.2, 1.2, 44100).astype(np.float64)
    src = tmp_path / "a.wav"
    sf.write(src, x, 44100, subtype="DOUBLE")
    wav, _ = pa.to_float32(src.read_bytes())
    (tmp_path / "b.wav").write_bytes(wav)
    y, sr = sf.read(tmp_path / "b.wav", dtype="float32")
    assert sr == 44100 and sf.info(tmp_path / "b.wav").subtype == "FLOAT"
    assert np.array_equal(y, x.astype(np.float32))  # values above 1.0 kept, no clipping


def test_pack_then_check(tmp_path):
    root = tmp_path / "src"
    (root / "x").mkdir(parents=True)
    for k in range(3):
        sf.write(root / "x" / f"{k}.wav", np.full(100, k / 10), 44100, subtype="DOUBLE")
    man = tmp_path / "m.tsv"
    paths = "".join(f"{p}\n" for p in sorted((root / "x").glob("*.wav")))
    tar = subprocess.run([sys.executable, _path, "pack", "--root", root, "--manifest", man],
                         input=paths.encode(), capture_output=True, check=True).stdout
    dest = tmp_path / "dest"
    dest.mkdir()
    subprocess.run(["tar", "-x", "-C", dest], input=tar, check=True)
    ok = subprocess.run([sys.executable, _path, "check", "--dir", dest, "--manifest", man], capture_output=True, text=True)
    assert ok.returncode == 0 and "3/3" in ok.stdout
    (dest / "x" / "1.wav").write_bytes(b"junk")
    assert subprocess.run([sys.executable, _path, "check", "--dir", dest, "--manifest", man]).returncode == 1
