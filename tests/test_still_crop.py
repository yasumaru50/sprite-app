"""Still App の「四角く切り抜く」（retrocore/still/crop.py、--crop X,Y,幅,高さ）のテスト。

- 数は元の画像の画素の整数。切り抜くのは工程のいちばん初め（マス目を探す・縮める・--aspect の前）
- はみ出す四角・幅や高さが 0 以下は、日本語のエラーで止める（黙って直さない）
- 切り抜いた部分が横のマス数より狭いときは、拡大せずにエラー（「切り抜く範囲を広げるか、--width を小さくする」）
- 切り抜かない（既定）ときは、初めの設定 3 つとも前とバイト単位で同じ。CLI とブラウザ版で同じバイト列
テスト画像はコードで合成する。
"""

import base64
import hashlib
import io
import json

import numpy as np
import pytest
from PIL import Image

from apps.still import cli
from int32_numpy import AVAILABLE, emulate_int32
from retrocore.still import crop as crop_mod
from retrocore.still.convert import (ITEMS, MODES, StillError, StillSettings, convert_still, convert_still_bytes,
                                     image_size_for_web, spec, still_for_web)
from synth_still import enlarge_scene, make_scene


def _png(rgb) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def make_gradient(w: int, h: int) -> np.ndarray:
    """場所ごとに色が違う絵（どこを切り抜いたかが色で分かる）。"""
    yy, xx = np.mgrid[0:h, 0:w]
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[..., 0] = (xx * 255 // max(1, w - 1)).astype(np.uint8)
    rgb[..., 1] = (yy * 255 // max(1, h - 1)).astype(np.uint8)
    rgb[..., 2] = 80
    return rgb


@pytest.fixture(scope="module")
def scene_png():
    """マス目を探せる、AI 風に拡大した 1 枚絵（48×30 ドットを 1 ドット 9〜11px に。476×311px）。"""
    return _png(enlarge_scene(make_scene(48, 30))[..., :3])


# ---- 値の読み方 ----

def test_parse_crop():
    assert crop_mod.parse_crop("10,20,300,200") == (10, 20, 300, 200)
    assert crop_mod.parse_crop(" 0 , 0 , 1 , 1 ") == (0, 0, 1, 1)
    assert crop_mod.parse_crop([5, 6, 7, 8]) == (5, 6, 7, 8)
    assert crop_mod.parse_crop("1，2、3,4") == (1, 2, 3, 4)
    for none in (None, "", "none"):
        assert crop_mod.parse_crop(none) is None
    for bad in ("10,20,300", "10,20,300,200,1", "a,b,c,d", "1.5,0,10,10", "10x20x30x40", [1, 2, 3, True], "１,2,3,4"):
        with pytest.raises(ValueError, match="X,Y,幅,高さ"):
            crop_mod.parse_crop(bad)
    for bad in ("0,0,0,10", "0,0,10,0", "0,0,-5,10"):
        with pytest.raises(ValueError, match="幅と高さは 1 以上"):
            crop_mod.parse_crop(bad)
    with pytest.raises(ValueError, match="0 以上"):
        crop_mod.parse_crop("-1,0,10,10")


def test_crop_is_an_item_right_after_orient():
    assert ITEMS.index("orient") + 1 == ITEMS.index("crop") < ITEMS.index("find_grid") < ITEMS.index("aspect")
    for mode, m in MODES.items():
        assert m["crop"] is None, mode
    assert spec()["guide"]["items"]["crop"]["cli"] == "--crop"
    assert "3 倍以上" in spec()["guide"]["items"]["crop"]["lines"][1][1]


# ---- 切り抜かない（既定）ときは前と同じバイト列 ----

# 変更前の出力（PNG・JSON）の SHA-256。合成画像を 3 つの初めの設定で変換したもの
LEGACY = {
    "pc98": ("04f68c6c0b89550d7736417c2b43985ba1840dff5be3de4ccab7f0031dc245df",
             "a9bde83a121643cf02c25bd4f1125f82eb358998f48fa120b02d212e66f6fd5b"),
    "modern": ("55e00597fff70bacea401f8cb70bee0ef3bcc3332094d4e2bdc804b1d566b889",
               "c749b8d148a2ea8fc25b1659248c6434c0e765f5b996948b371665222d8828e1"),
    "photo": ("7711e1fc0f4df801cf444d5fc6d5c6ac6d15ae96f3437bc97178c57897d20811",
              "be519a0f7c1ae282adbe2d0fe7735fdbcf2508413cedc6c8cb1a3f03b6ef479e"),
}


@pytest.mark.parametrize("mode", list(LEGACY))
def test_default_output_is_unchanged(scene_png, mode):
    assert hashlib.sha256(scene_png).hexdigest() == "cf31acab05207df13085a8a6af5a4e2f0f6272c4eb48faeb2ae5c6527a7a50a1"
    for values in ({"mode": mode}, {"mode": mode, "crop": None}, {"mode": mode, "crop": ""}):
        out = convert_still_bytes(scene_png, "scene.png", values)
        assert (hashlib.sha256(out["png"]).hexdigest(), hashlib.sha256(out["json"].encode("utf-8")).hexdigest()) \
            == LEGACY[mode]
        assert "crop" not in out["info"] and "crop" not in out["info"]["settings"]


# ---- 切り抜き ----

def test_crop_is_the_same_as_converting_the_cropped_image():
    rgb = make_gradient(600, 400)
    for mode in ("photo", "modern"):
        s = dict(width=80) if mode == "modern" else {}
        a = convert_still(rgb, StillSettings.from_mode(mode, crop=(100, 50, 400, 300), **s))
        b = convert_still(np.ascontiguousarray(rgb[50:350, 100:500]), StillSettings.from_mode(mode, **s))
        assert np.array_equal(a.index, b.index) and np.array_equal(a.palette, b.palette)
        # マスの境目は元の画像の座標で書く
        assert a.dots.describe()["area"] == [100, 50, 500, 350]
        assert a.input_size == (600, 400)


def test_width_applies_to_the_cropped_part():
    res = convert_still(make_gradient(1200, 900), StillSettings.from_mode("photo", crop=(300, 300, 400, 300), width=200))
    assert res.dots.size == (200, 150)


def test_json_records_the_crop(scene_png):
    info = convert_still_bytes(scene_png, "s.png", {"mode": "photo", "width": 100, "crop": [50, 40, 300, 200]})["info"]
    assert info["crop"] == {"rect": [50, 40, 300, 200], "box": [50, 40, 350, 240]}
    assert info["input"] == {"width": 476, "height": 311}
    assert info["settings"]["crop"] == [50, 40, 300, 200]
    pre = info["preset"]
    assert list(pre["changed"]) == ["crop", "width"]
    assert pre["changed"]["crop"] == {"preset": None, "used": [50, 40, 300, 200]}
    assert pre["values"]["crop"] == [50, 40, 300, 200] and list(pre["values"])[1] == "crop"
    # JSON の並びは 入力 → 切り抜き → マス目
    keys = list(info)
    assert keys.index("input") < keys.index("crop") < keys.index("dots")


def test_grid_inside_the_crop(scene_png):
    """マス目を探すときも、切り抜いた中で探す（マスの境目は元の画像の座標）。"""
    info = convert_still_bytes(scene_png, "s.png", {"mode": "modern", "crop": [50, 40, 300, 200]})["info"]
    assert info["dots"]["method"] == "grid"
    x0, y0, x1, y1 = info["dots"]["area"]
    assert 50 <= x0 < x1 <= 350 and 40 <= y0 < y1 <= 240
    full = convert_still_bytes(scene_png, "s.png", {"mode": "modern"})["info"]
    assert info["picture"]["width"] < full["picture"]["width"]


# ---- --aspect との組み合わせ ----

def test_aspect_cuts_inside_the_crop():
    rgb = make_gradient(1000, 800)
    res = convert_still(rgb, StillSettings.from_mode("photo", crop=(100, 100, 600, 600), aspect=(16, 9), anchor=(50, 0)))
    assert res.dots.size == (320, 180)
    # 600×600 の中で 16:9（600×338）。上寄せなので上は切らない。数は元の画像の座標
    a = res.aspect
    assert a["stage"] == "input" and a["box"] == [100, 100, 700, 438]
    assert a["cut"] == {"left": 0, "top": 0, "right": 0, "bottom": 262}
    assert res.crop["box"] == [100, 100, 700, 700]
    same = convert_still(np.ascontiguousarray(rgb[100:700, 100:700]),
                         StillSettings.from_mode("photo", aspect=(16, 9), anchor=(50, 0)))
    assert np.array_equal(res.index, same.index)


def test_aspect_in_cells_inside_the_crop(scene_png):
    info = convert_still_bytes(scene_png, "s.png", {"mode": "modern", "crop": [50, 40, 300, 200], "aspect": "1:1"})["info"]
    a = info["aspect"]
    assert a["stage"] == "cells" and info["picture"]["width"] == info["picture"]["height"]
    assert a["box"] == info["dots"]["area"]
    assert 50 <= a["box"][0] and a["box"][2] <= 350 and 40 <= a["box"][1] and a["box"][3] <= 240


# ---- 止めるとき ----

@pytest.mark.parametrize("rect, word", [((400, 0, 100, 10), "右に 24px"), ((0, 300, 10, 20), "下に 9px"),
                                        ((476, 311, 1, 1), "はみ出しています")])
def test_overflow_is_an_error(scene_png, rect, word):
    with pytest.raises(StillError) as e:
        convert_still_bytes(scene_png, "s.png", {"mode": "photo", "crop": list(rect)})
    assert e.value.kind == "crop" and word in str(e.value) and "476×311px" in str(e.value)


def test_too_narrow_crop_is_an_error_without_enlarging(scene_png):
    with pytest.raises(StillError) as e:
        convert_still_bytes(scene_png, "s.png", {"mode": "photo", "crop": [0, 0, 100, 100]})
    msg = str(e.value)
    assert e.value.kind == "width" and "横のマス数（320）" in msg and "100px" in msg
    assert "切り抜く範囲を広げるか、--width を小さく" in msg
    # 比率と一緒でも同じ言葉
    with pytest.raises(StillError, match="切り抜く範囲を広げるか"):
        convert_still_bytes(scene_png, "s.png", {"mode": "photo", "crop": [0, 0, 300, 300], "aspect": "1:1"})


# ---- CLI ----

def test_cli_reads_the_crop_and_matches_the_web(tmp_path, scene_png):
    cases = [(_png(make_gradient(900, 700)), ["--mode", "photo", "--crop", "100,80,640,480"],
              {"mode": "photo", "crop": [100, 80, 640, 480]}),
             (_png(make_gradient(900, 700)), ["--mode", "photo", "--crop", "100,80,700,500", "--aspect", "16:9",
                                              "--anchor", "50,20"],
              {"mode": "photo", "crop": "100,80,700,500", "aspect": [16, 9], "anchor": [50, 20]}),
             (scene_png, ["--mode", "pc98", "--crop", "50,40,300,200"], {"mode": "pc98", "crop": [50, 40, 300, 200]})]
    for i, (data, args, values) in enumerate(cases):
        src = tmp_path / f"in{i}.png"
        src.write_bytes(data)
        assert cli.main([str(src), "--out", str(tmp_path / f"o{i}"), "-q", *args]) == 0
        web = json.loads(still_for_web(data, src.name, json.dumps(values)))
        assert web["ok"], web
        assert base64.b64decode(web["png_base64"]) == (tmp_path / f"o{i}.png").read_bytes()
        assert web["json_text"] == (tmp_path / f"o{i}.json").read_text(encoding="utf-8")
        assert web["crop"] == json.loads(web["json_text"])["crop"]


def test_cli_errors(tmp_path, capsys):
    src = tmp_path / "in.png"
    src.write_bytes(_png(make_gradient(200, 150)))
    for bad, word in (("10,10,100", "X,Y,幅,高さ"), ("0,0,0,10", "1 以上"), ("a,b,c,d", "X,Y,幅,高さ")):
        with pytest.raises(SystemExit):
            cli.main([str(src), "--width", "32", "--crop", bad])
        assert word in capsys.readouterr().err
    assert cli.main([str(src), "--out", str(tmp_path / "o"), "--width", "32", "--crop", "100,100,150,10"]) == 1
    assert "はみ出しています" in capsys.readouterr().err
    assert cli.main([str(src), "--out", str(tmp_path / "o"), "--width", "64", "--crop", "0,0,50,50"]) == 1
    assert "切り抜く範囲を広げるか、--width を小さく" in capsys.readouterr().err
    assert cli.main([str(src), "--out", str(tmp_path / "o"), "--width", "32", "--crop", "20,10,120,90"]) == 0
    assert "四角く切り抜き（X 20・Y 10・幅 120・高さ 90。元の画像は 200×150px）" in capsys.readouterr().out
    web = json.loads(still_for_web(src.read_bytes(), "in.png", json.dumps({"width": 32, "crop": [0, 0, 300, 10]})))
    assert not web["ok"] and web["kind"] == "crop" and "はみ出し" in web["error"]


# ---- 画面の大きさ（向きを直す・直さない） ----

def test_image_size_for_web_follows_the_orientation():
    img = Image.fromarray(make_gradient(60, 40))
    exif = Image.Exif()
    exif[0x0112] = 6   # 90 度回す向き
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    data = buf.getvalue()
    got = json.loads(image_size_for_web(data))
    assert got == {"ok": True, "raw": [60, 40], "oriented": [40, 60], "orientation": 6}
    # 向きを直すときは、直した後の座標で切り抜く（縦長 40×60 の中なら 0,0,40,60 まで）
    ok = convert_still_bytes(data, "p.jpg", {"mode": "photo", "width": 8, "crop": [0, 20, 40, 40]})
    assert ok["info"]["crop"]["box"] == [0, 20, 40, 60]
    with pytest.raises(StillError, match="はみ出し"):
        convert_still_bytes(data, "p.jpg", {"mode": "photo", "width": 8, "crop": [0, 0, 60, 40]})
    plain = json.loads(image_size_for_web(_png(make_gradient(30, 20))))
    assert plain["raw"] == plain["oriented"] == [30, 20]
    assert not json.loads(image_size_for_web(b"not an image"))["ok"]


@pytest.mark.skipif(not AVAILABLE, reason="intp と int64 を区別できない環境（Windows など）")
def test_runs_with_32bit_intp():
    rgb = make_gradient(900, 700)
    s = dict(crop=(100, 80, 700, 500), aspect=(16, 9))
    want = convert_still(rgb, StillSettings.from_mode("photo", **s))
    with emulate_int32():
        got = convert_still(rgb, StillSettings.from_mode("photo", **s))
    assert np.array_equal(want.index, got.index)
