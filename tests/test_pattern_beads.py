"""Pattern App のビーズ織りの図案（`retrocore/pattern/beads.py`、CLI の `--stitch … --beads`）のテスト。

編み方の読み取り・段の並び（織機・ブリック・ペヨーテ）・粒の数・図の大きさ・ファイル・付けないときは前と同じ・エラー、を確かめる。
"""

import io
import json

import numpy as np
import pytest
from PIL import Image

from retrocore.pattern import PatternError, PatternSettings, make_pattern
from retrocore.pattern import beads
from retrocore.pattern.stitch import StitchSettings, stitch_from_values

SMALL = {"png_width": 64, "pixel_sizes": (16, 32)}
GRID = np.array([[0, 1, 2, 2],
                 [1, 1, 0, 2],
                 [2, 0, 0, 1]], dtype=np.uint8)


def test_parse_choice():
    assert beads.parse_choice("all") == ("loom", "brick", "peyote")
    assert beads.parse_choice("Peyote, loom,peyote") == ("peyote", "loom")
    for bad in ("", "square", "loom,x"):
        with pytest.raises(PatternError):
            beads.parse_choice(bad)


def test_rows_loom_and_brick():
    loom = beads.rows_of(GRID, "loom")
    assert [r for _, r in loom] == GRID.tolist()
    brick = beads.rows_of(GRID, "brick")
    assert [r for _, r in brick] == [[0, 1, 2, 2], [2, 0, 1, 1], [2, 0, 0, 1]]   # 往復


def test_rows_peyote():
    rows = beads.rows_of(GRID, "peyote")
    assert rows[0] == ("Rows 1&2", [0, 1, 2, 2])
    # 3 段目は 2 行目の偶数列を右から左、4 段目は 2 行目の奇数列を左から右
    assert rows[1] == ("Row 3", [0, 1]) and rows[2] == ("Row 4", [1, 2])
    assert len(rows) == 2 * GRID.shape[0] - 1
    assert sum(len(r) for _, r in rows) == GRID.size


def test_runs_and_labels():
    assert beads.runs([1, 1, 0, 2, 2, 2]) == [(1, 2), (0, 1), (2, 3)]
    lab = beads.labels(28)
    assert lab[:3] == ["A", "B", "C"] and lab[26:] == ["AA", "AB"]


def test_word_chart_counts():
    text = beads.word_chart(GRID, "loom", ["Bg", "Red", "Black"], "Test")
    assert "Size: 4 x 3 beads" in text and "A = Bg (4 beads)" in text and "C = Black (4 beads)" in text
    assert "Row 1: 1A, 1B, 2C" in text


def _make(kinds="all", **kw):
    st = stitch_from_values("40", shape="square", floss="321,310", beads=kinds, **kw)
    return make_pattern(PatternSettings(motif="asanoha", stitch=st, **SMALL), "x")


def test_make_files_and_record():
    res = _make()
    info = json.loads(res.files["_stitch.json"])
    w, h = info["stitch"]["total"]
    rec = info["beads"]
    assert rec["kinds"] == ["loom", "brick", "peyote"] and sum(rec["counts"].values()) == w * h
    for k in rec["kinds"]:
        assert rec[k]["beads"] == [w, h]
        bw, bh = beads.BEAD_PX[k]
        img = Image.open(io.BytesIO(res.files[f"_beads_{k}.png"]))
        assert img.size == (w * bw + (bw // 2 if k == "brick" else 0) + 2, h * bh + (bh // 2 if k == "peyote" else 0) + 2)
        txt = res.files[f"_beads_{k}.txt"].decode()
        assert "DMC 321 Red" in txt and f"x_beads_{k}.txt" in info["files"]
    assert res.info["stitch"]["beads"] == {"loom": [w, h], "brick": [w, h], "peyote": [w, h]}
    # 同じ設定なら同じバイト
    assert _make().files["_beads_peyote.png"] == res.files["_beads_peyote.png"]


def test_no_beads_unchanged():
    st = stitch_from_values("40", shape="square", floss="321,310")
    res = make_pattern(PatternSettings(motif="asanoha", stitch=st, **SMALL), "x")
    assert not any("beads" in f for f in res.files) and "beads" not in json.loads(res.files["_stitch.json"])


def test_errors():
    with pytest.raises(PatternError):
        stitch_from_values(None, beads="loom")       # --stitch が無い
    with pytest.raises(PatternError):
        StitchSettings(40, 40, beads=("square",)).validate()
