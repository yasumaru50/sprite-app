"""Pattern App の「刺したように見える見本画像」（`retrocore/pattern/stitched.py`、CLI の `--stitch … --stitched`）のテスト。

見本画像の目がマス目と同じ（どの目も、真ん中の色がその目の糸か布の色にいちばん近い）・大きさ・1 目の画素・枠あり / 枠なし・
同じ設定なら同じバイト・CLI と画面の一致・作らないときは前と同じ・エラー・処理系で値が変わる計算を使っていない、を確かめる。
テストの入力はコードで作る。
"""

import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from apps.pattern.cli import main as cli_main
from int32_numpy import AVAILABLE, emulate_int32
from retrocore.pattern import PatternError, PatternSettings, make_pattern, web
from retrocore.pattern import stitched as stitched_mod
from retrocore.pattern.stitch import StitchSettings, stitch_from_values
from retrocore.pattern.stitched import CELL_RANGE, DEFAULT_SIZE, cell_size, cell_tiles, render

SMALL = {"png_width": 64, "pixel_sizes": (16, 32)}


def _make(motif="seigaiha", **kw):
    st = StitchSettings(**{"width": 64, "height": 64, **kw})
    return make_pattern(PatternSettings(motif=motif, stitch=st, **SMALL), "x")


def _index_and_palette(res):
    im = Image.open(io.BytesIO(res.files["_stitch.png"]))
    index = np.asarray(im)
    n = int(index.max()) + 1
    palette = np.asarray(im.getpalette()[:3 * n], dtype=np.int64).reshape(n, 3)
    return index, palette


def _cells_match(arr, index, palette, c, ox, oy, within=None):
    """どの目も、真ん中の画素の色がその目の番号の色（0 は布）にいちばん近い。within=(中心 x, 中心 y, 半径) なら、真ん中がその円の中の目だけ。"""
    th, tw = index.shape
    ys = oy + np.arange(th) * c + c // 2
    xs = ox + np.arange(tw) * c + c // 2
    centers = arr[ys][:, xs].astype(np.int64)                      # (th, tw, 3)
    dist = ((centers[:, :, None, :] - palette[None, None, :, :]) ** 2).sum(axis=3)
    nearest = np.argmin(dist, axis=2)
    if within is None:
        return np.array_equal(nearest, index)
    cx, cy, r = within
    keep = (xs[None, :] + 0.5 - cx) ** 2 + (ys[:, None] + 0.5 - cy) ** 2 < r * r
    assert np.count_nonzero(keep & (index != 0)) == np.count_nonzero(index)   # 刺す目は全部調べる
    return np.array_equal(nearest[keep], index[keep])


# ---- 絵 ----

@pytest.mark.parametrize("floss,fabric", [(("blanc", "3820"), "#1f3a5f"), (("336", "321"), "#f4efe4"),
                                          (("321", "3371"), "#f4efe4")])
def test_plain_cells_match_the_grid(floss, fabric):
    index, palette = _index_and_palette(_make(floss=floss, fabric=fabric, border=2))
    size = 800
    arr, c = render(index, palette, "plain", size)
    assert arr.shape == (size, size, 3) and arr.dtype == np.uint8
    assert c == int(0.9 * size // 68)
    th, tw = index.shape
    assert _cells_match(arr, index, palette, c, (size - tw * c) // 2, (size - th * c) // 2)


def test_hoop_cells_match_the_grid_and_fit_inside():
    res = _make(floss=("blanc", "3820"), fabric="#1f3a5f", border=2)
    index, palette = _index_and_palette(res)
    size = 1000
    arr, c = render(index, palette, "hoop", size)
    th, tw = index.shape
    g = stitched_mod._hoop_geometry(size)
    oy = int(np.floor(g["cy"] - th * c / 2.0))
    assert _cells_match(arr, index, palette, c, (size - tw * c) // 2, oy, (g["cx"], g["cy"], g["rf"]))
    # 刺す目の角は、どれも枠の内側（布が見える所）に入る
    ys, xs = np.nonzero(index)
    for cx_, cy_ in ((xs, ys), (xs + 1, ys), (xs, ys + 1), (xs + 1, ys + 1)):
        px = (size - tw * c) // 2 + cx_ * c - g["cx"]
        py = oy + cy_ * c - g["cy"]
        assert np.sqrt(px * px + py * py).max() < g["rf"]
    # 四隅は背景の色に近い（枠の外）
    assert np.abs(arr[0, 0].astype(int) - np.array(stitched_mod.BACKGROUND)).max() <= 2


def test_cell_size_ranges():
    tiny = np.ones((2, 2), dtype=np.uint8)
    assert cell_size(tiny, "hoop", 2000) == CELL_RANGE["hoop"][1]
    assert cell_size(tiny, "plain", 2000) == CELL_RANGE["plain"][1]
    big = np.ones((400, 400), dtype=np.uint8)
    assert cell_size(big, "hoop", 600) == CELL_RANGE["hoop"][0]
    # 刺す目が無くても描ける
    arr, c = render(np.zeros((10, 10), dtype=np.uint8), [(255, 255, 255)], "hoop", 600)
    assert arr.shape == (600, 600, 3)


def test_cell_tiles_shape_and_thread_on_top():
    tiles = cell_tiles([(240, 236, 228), (200, 30, 40)], 16)
    assert tiles.shape == (2, 16, 16, 3)
    # 目の真ん中は糸の色に近く、布の目の真ん中は布の色に近い
    assert np.abs(tiles[1, 8, 8] - np.array([200, 30, 40])).max() < 40
    assert np.abs(tiles[0, 8, 8] - np.array([240, 236, 228])).max() < 40


def test_same_settings_same_bytes():
    a = _make(floss=("336", "321"), fabric="#f4efe4", stitched=("hoop", "plain"), stitched_size=600)
    b = _make(floss=("336", "321"), fabric="#f4efe4", stitched=("hoop", "plain"), stitched_size=600)
    for k in ("_stitched_hoop.png", "_stitched_plain.png"):
        assert a.files[k] == b.files[k]
        assert Image.open(io.BytesIO(a.files[k])).size == (600, 600)


def test_record_in_json():
    res = _make(floss=("blanc",), stitched=("plain",), stitched_size=700)
    info = json.loads(res.files["_stitch.json"])
    assert info["stitched"]["frames"] == ["plain"] and info["stitched"]["size"] == [700, 700]
    assert info["stitched"]["cell_px"]["plain"] == int(0.9 * 700 // 68)
    assert "x_stitched_plain.png" in info["files"] and "x_stitched_hoop.png" not in info["files"]
    assert "_stitched_hoop.png" not in res.files
    top = json.loads(res.files[".json"])
    assert top["stitch"]["stitched"] == {"frames": ["plain"], "size": [700, 700],
                                         "cell_px": {"plain": int(0.9 * 700 // 68)}}


def test_without_stitched_same_as_before():
    with_img = _make(floss=("3750",), stitched=("hoop",), stitched_size=600)
    without = _make(floss=("3750",))
    assert not any("stitched" in k for k in without.files)
    a = json.loads(with_img.files["_stitch.json"])
    b = json.loads(without.files["_stitch.json"])
    assert "stitched" not in b
    a.pop("stitched")
    a["files"].remove("x_stitched_hoop.png")
    assert a == b
    for k in ("_stitch.png", "_stitch_preview.png"):
        assert with_img.files[k] == without.files[k]


# ---- CLI と画面 ----

def test_cli_and_web_match(tmp_path):
    cli_main(["seigaiha", "--out", str(tmp_path / "s"), "--png-width", "64", "--pixel-sizes", "16,32",
              "--stitch", "64", "--border", "2", "--floss", "blanc,3820", "--fabric", "#1f3a5f",
              "--stitched", "both", "--stitched-size", "600"])
    res = json.loads(web.pattern_for_web(json.dumps({
        "motif": "seigaiha", "out": "s", "png_width": 64, "pixel_sizes": "16,32", "color_mode": "preset", "preset": "ai",
        "stitch": {"size": "64", "border": "2", "floss": "blanc,3820", "fabric": "#1f3a5f",
                   "stitched": "both", "stitched_size": "600"}})))
    assert res["ok"], res
    files = {f["name"]: base64.b64decode(f["data"]) for f in res["files"]}
    assert "s_stitched_hoop.png" in files and "s_stitched_plain.png" in files
    assert sorted(files) == sorted(p.name for p in tmp_path.iterdir())
    for name, data in files.items():
        assert (tmp_path / name).read_bytes() == data, name
    assert res["info"]["stitch"]["stitched"]["size"] == [600, 600]


def test_cli_default_is_hoop_at_default_size(tmp_path):
    st = stitch_from_values("64", stitched="hoop")
    assert st.stitched == ("hoop",) and st.stitched_size == DEFAULT_SIZE
    assert stitch_from_values("64", stitched="both").stitched == ("hoop", "plain")


def test_cli_errors(capsys):
    assert cli_main(["seigaiha", "--stitched"]) == 2
    assert "--stitch" in capsys.readouterr().err
    assert cli_main(["seigaiha", "--stitch", "64", "--stitched-size", "800"]) == 2
    assert "--stitched" in capsys.readouterr().err
    assert cli_main(["seigaiha", "--stitch", "64", "--stitched", "--stitched-size", "100"]) == 2
    assert "600" in capsys.readouterr().err
    with pytest.raises(PatternError):
        stitch_from_values("64", stitched="round")
    with pytest.raises(PatternError):
        render(np.zeros((4, 4), dtype=np.uint8), [(0, 0, 0)], "square", 600)


def test_web_spec_has_stitched():
    s = web.spec()["stitch"]
    assert s["stitched_choices"] == ["hoop", "plain", "both"] and s["default_stitched"] == "hoop"
    assert s["default_stitched_size"] == DEFAULT_SIZE and s["stitched_size_range"] == [600, 4000]


# ---- 処理系で値が変わらないように ----

def test_no_platform_dependent_math():
    """sin・exp などの関数・乱数・Pillow の描画を使わない（CLI と Pyodide で同じバイトにするため）。"""
    src = Path(stitched_mod.__file__).read_text(encoding="utf-8")
    code = "\n".join(line.split("#")[0] for line in src.splitlines())
    for word in ("np.sin", "np.cos", "np.exp", "np.log", "np.power", "np.arctan", "np.random", "ImageDraw",
                 "ImageFilter", "math.", "**"):
        assert word not in code, word


@pytest.mark.skipif(not AVAILABLE, reason="intp と int64 を区別できない環境（Windows など）")
def test_int32():
    with emulate_int32():
        _make(floss=("blanc", "3820"), stitched=("hoop", "plain"), stitched_size=600)
        _make(motif="asanoha", width=150, height=100, shape="square", stitch_ground=True, stitched=("hoop",),
              stitched_size=600)
