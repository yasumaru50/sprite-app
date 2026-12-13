"""Pattern App のクロスステッチのマス目（`retrocore/pattern/stitch.py`、CLI の `--stitch`）のテスト。

目の数・円の切り方（左右・上下の対称）・縁の幅・刺さない所が透明・色ごとの数の合計・孤立した目の数え方・大きさの表・
糸の番号・CLI と画面の一致、と、マス目を作らないときの今の出力が前と同じことを確かめる。テストの入力はコードで作る。
"""

import base64
import hashlib
import io
import json

import numpy as np
import pytest
from PIL import Image

from apps.pattern.cli import main as cli_main
from int32_numpy import AVAILABLE, emulate_int32
from retrocore.pattern import PatternError, PatternSettings, make_pattern, web
from retrocore.pattern.stitch import (COUNTS, PREVIEW_SCALE, StitchSettings, choose_tile, isolated_mask, load_floss,
                                      parse_floss, parse_size, shape_masks, stitch_from_values)

SMALL = {"png_width": 64, "pixel_sizes": (16, 32)}


def _png(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img.load()
    return img


def _make(motif="seigaiha", **kw):
    st = StitchSettings(**{"width": 64, "height": 64, **kw})
    return make_pattern(PatternSettings(motif=motif, stitch=st, **SMALL), "x")


# ---- マス目を作らないときは前と同じ ----

# このテストを足す前の main の make_pattern() の出力（ファイル名と中身を名前の順に並べた SHA-256）
LEGACY = {
    ("seigaiha", ()): "fa3e49490b45bc74de03d8f25388e46755ae1382ded8069c625aa39617343ace",
    ("asanoha", (("preset", "shu"),)): "a5232ce3e5895ab81d8514051ccfcec53e737c23d1064895caf4cb89432fed2d",
    ("shippo", (("colors", ("#203040", "#e0d0a0")),)): "e810c86c67c6777b8f3cfea372639057fa524cf01546435304020eb7d8e3bbed",
}


@pytest.mark.parametrize("motif, kw", list(LEGACY))
def test_output_without_stitch_is_unchanged(motif, kw):
    res = make_pattern(PatternSettings(motif=motif, **SMALL, **dict(kw)), "x")
    assert not any("stitch" in k for k in res.files) and "stitch" not in res.info
    h = hashlib.sha256()
    for k in sorted(res.files):
        h.update(k.encode())
        h.update(res.files[k])
    assert h.hexdigest() == LEGACY[(motif, kw)]


# ---- 形・縁・透明 ----

@pytest.mark.parametrize("w, h, shape, border", [(64, 64, "circle", 2), (60, 40, "circle", 3), (33, 33, "circle", 0),
                                                 (64, 48, "square", 2)])
def test_masks_symmetric_and_border_width(w, h, shape, border):
    inner, ring = shape_masks(w, h, shape, border)
    assert inner.shape == (h + 2 * border, w + 2 * border)
    assert not (inner & ring).any()
    for m in (inner, ring):
        assert (m == m[:, ::-1]).all() and (m == m[::-1, :]).all()     # 左右・上下に対称
    # 真ん中の行・列で、縁はちょうど border 目
    cy, cx = inner.shape[0] // 2, inner.shape[1] // 2
    assert ring[cy, :cx].sum() == border and ring[:cy, cx].sum() == border
    assert inner[cy].sum() == w and inner[:, cx].sum() == h            # 円も真ん中では幅・高さいっぱい
    if shape == "square":
        assert inner.sum() == w * h and ring.sum() == (w + 2 * border) * (h + 2 * border) - w * h
    else:
        assert not inner[0, 0] and not ring[0, 0]                     # 円の角は刺さない


def test_stitch_png_sizes_transparency_and_counts():
    res = _make(border=2, floss=("blanc", "3820"))
    img = _png(res.files["_stitch.png"])
    assert img.mode == "P" and img.size == (68, 68) and img.info.get("transparency") == 0
    idx = np.asarray(img)
    inner, ring = shape_masks(64, 64, "circle", 2)
    assert (idx[~(inner | ring)] == 0).all()                          # 形の外は透明
    assert (idx[ring] != 0).all()                                     # 縁は全部刺す
    info = json.loads(res.files["_stitch.json"])
    border = next(c for c in info["colors"] if "border" in c["roles"])
    assert border["stitches"] == int(ring.sum()) and border["floss"] == "3820"
    assert info["stitches"] == int(np.count_nonzero(idx)) == sum(c["stitches"] for c in info["colors"])
    assert info["stitch"]["ground"] == "skipped" and info["stitch"]["total"] == [68, 68]
    # 地を刺さないので、柄を置く所の中にも透明がある（布の色）
    assert (idx[inner] == 0).any()
    pal = img.getpalette()[:3]
    assert "#%02x%02x%02x" % tuple(pal) == info["fabric"] == "#1f3a5f"   # 番号 0 は布の色（既定は地の色）


def test_stitch_ground_and_floss_third():
    res = _make(stitch_ground=True, floss=("blanc", None, "939"), border=0)
    idx = np.asarray(_png(res.files["_stitch.png"]))
    inner, _ = shape_masks(64, 64, "circle", 0)
    assert (idx[inner] != 0).all() and (idx[~inner] == 0).all()
    info = json.loads(res.files["_stitch.json"])
    assert [c["roles"] for c in info["colors"]] == [["ground"], ["figure"]]
    assert info["colors"][0]["floss"] == "939" and info["stitch"]["ground"] == "stitched"


def test_border_same_color_merges_into_one_thread():
    res = _make(border=2)                     # 糸の番号も縁の色も無い → 縁は柄と同じ色
    info = json.loads(res.files["_stitch.json"])
    assert len(info["colors"]) == 1 and info["colors"][0]["roles"] == ["figure", "border"]
    res = _make(border=2, border_color="#c9a24a")
    info = json.loads(res.files["_stitch.json"])
    assert [c["hex"] for c in info["colors"]] == ["#f4efe4", "#c9a24a"]


# ---- 孤立した目 ----

def test_isolated_mask_counts_diagonals():
    a = np.zeros((7, 7), dtype=np.uint8)
    a[1, 1] = 1                               # まわりに何も無い → 孤立
    a[4, 4] = a[5, 5] = 2                     # ななめにつながる → 孤立しない
    a[3, 1] = 2                               # となりに違う色だけ → 孤立
    a[2, 1] = 1                               # (1,1) と縦につながる
    m = isolated_mask(a)
    assert m.sum() == 1 and m[3, 1]
    a[2, 1] = 0
    assert isolated_mask(a).sum() == 2


def test_isolated_reported_with_positions_and_warning():
    res = _make(tile=16, floss=("blanc", "3820"))   # 16 目の青海波は円で切れて、縁と違う色の孤立した目ができる
    info = json.loads(res.files["_stitch.json"])
    idx = np.asarray(_png(res.files["_stitch.png"]))
    assert info["isolated"]["count"] == int(isolated_mask(idx).sum()) > 0
    for x, y in info["isolated"]["positions"]:
        assert isolated_mask(idx)[y, x]
    assert sum(c["isolated"] for c in info["colors"]) == info["isolated"]["count"]
    assert any("孤立した目" in w for w in res.warnings)


# ---- タイル・大きさ・色 ----

def test_choose_tile_divides_and_warns():
    st = StitchSettings(64, 64)
    assert choose_tile("seigaiha", st, 1, None)[0] == 32
    assert choose_tile("asanoha", st, 1, None)[0] == 32
    assert choose_tile("shippo", StitchSettings(60, 60), 1, None)[0] == 30
    size, _, warns = choose_tile("shippo", StitchSettings(50, 50), 1, None)
    assert 50 % size and len(warns) == 2 and "48・64" in warns[0]
    with pytest.raises(PatternError, match="32 目から"):
        choose_tile("asanoha", StitchSettings(64, 64, tile=16), 1, None)
    with pytest.raises(PatternError, match="近い大きさ"):
        choose_tile("seigaiha", StitchSettings(64, 64, tile=18), 1, None)


def test_size_table_and_preview():
    res = _make(width=70, height=42, border=0, shape="square")
    info = json.loads(res.files["_stitch.json"])
    assert [s["count"] for s in info["sizes"]] == list(COUNTS)
    s14 = info["sizes"][0]
    assert s14["inch"] == [5.0, 3.0] and s14["cm"] == [12.7, 7.6]
    prev = _png(res.files["_stitch_preview.png"])
    assert prev.mode == "RGB" and prev.size == (70 * PREVIEW_SCALE, 42 * PREVIEW_SCALE)
    arr = np.asarray(prev)
    # 線の無い所では、1 目の 8 × 8 画素が同じ色
    cell = arr[PREVIEW_SCALE + 1:2 * PREVIEW_SCALE - 1, PREVIEW_SCALE + 1:2 * PREVIEW_SCALE - 1].reshape(-1, 3)
    assert (cell == cell[0]).all()


def test_floss_table_and_parsing():
    table = load_floss()
    assert "310" in table and "blanc" in table
    for v in table.values():
        assert v["hex"].startswith("#") and len(v["hex"]) == 7 and v["name"]
    assert parse_floss("3750, 3865") == ("3750", "3865")
    assert parse_floss("blanc,,939") == ("blanc", None, "939")
    assert parse_size("64") == (64, 64) and parse_size("64x48") == (64, 48)
    with pytest.raises(PatternError, match="表にありません"):
        stitch_from_values("64", floss="9999")
    with pytest.raises(PatternError, match="--stitch"):
        stitch_from_values(None, border=3)
    with pytest.raises(PatternError, match="地も刺す"):
        stitch_from_values("64", floss="310,310,939")
    info = json.loads(_make(floss=("3750", "3865")).files["_stitch.json"])
    assert info["brand"] == "DMC" and "目安" in info["note"]
    assert [c["floss"] for c in info["colors"]] == ["3750", "3865"]


# ---- CLI と画面 ----

def test_cli_and_web_match(tmp_path):
    cli_main(["seigaiha", "--out", str(tmp_path / "s"), "--png-width", "64", "--pixel-sizes", "16,32",
              "--stitch", "48x40", "--shape", "circle", "--border", "3", "--floss", "3750,3865", "--fabric", "#efe8d6"])
    res = json.loads(web.pattern_for_web(json.dumps({
        "motif": "seigaiha", "out": "s", "png_width": 64, "pixel_sizes": "16,32", "color_mode": "preset", "preset": "ai",
        "stitch": {"size": "48x40", "shape": "circle", "border": "3", "floss": "3750,3865", "fabric": "#efe8d6"}})))
    assert res["ok"], res
    files = {f["name"]: base64.b64decode(f["data"]) for f in res["files"]}
    assert {"s_stitch.png", "s_stitch_preview.png", "s_stitch.json"} <= set(files)
    assert sorted(files) == sorted(p.name for p in tmp_path.iterdir())
    for name, data in files.items():
        assert (tmp_path / name).read_bytes() == data, name
    assert res["info"]["stitch"]["total"] == [54, 46]


def test_cli_errors(capsys):
    assert cli_main(["seigaiha", "--border", "2"]) == 2
    assert "--stitch" in capsys.readouterr().err
    assert cli_main(["seigaiha", "--stitch", "64", "--colorways", "ai"]) == 2
    assert "一緒に使えません" in capsys.readouterr().err


def test_web_spec_has_stitch():
    s = web.spec()["stitch"]
    assert s["default_shape"] == "circle" and s["default_border"] == 2
    assert {f["code"] for f in s["floss"]} == set(load_floss())


@pytest.mark.skipif(not AVAILABLE, reason="intp と int64 を区別できない環境（Windows など）")
def test_int32():
    with emulate_int32():
        for motif in ("seigaiha", "asanoha", "shippo"):
            _make(motif=motif, floss=("blanc", "3820"))
        _make(width=50, height=30, stitch_ground=True, tile=16)
