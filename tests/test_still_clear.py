"""Still App の「選んだ色を透明にする」（retrocore/still/clear.py、--clear X,Y・--clear-color 番号・--clear-corners）のテスト。

- つながった所（塗りつぶしと同じ。上下左右）・その色を全部・四隅から（角が同じ塊なら 1 回分）。組み合わせられる
- 透明は色を作らない: パレットの終わりに透明の番号を 1 つ足して tRNS で透明にする（今の色の番号は変えない。使われなくなった色も残す）
- 256 色でいっぱいのとき・全部が透明になるときは止める。絵の外・すでに透明・パレットに無い番号は警告して飛ばす
- 使わないときの出力は、初めの設定 3 つとも前とバイト単位で同じ。CLI とブラウザ版で同じバイト列
- 「色を入れ替えて動かす」に、透明にした PNG をそのまま渡せる（透明のまま GIF になる）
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
from retrocore.still import animate as am
from retrocore.still import clear as clear_mod
from retrocore.still import convert as convert_mod
from retrocore.still.convert import (ITEMS, MODES, StillError, StillSettings, clear_pick_for_web, convert_still,
                                     convert_still_bytes, spec, still_for_web)
from retrocore.still.pattern import label_regions
from synth_still import enlarge_scene, make_scene

SKY, GROUND, LINE, BODY, LIGHT = (204, 221, 255), (102, 85, 68), (17, 17, 17), (170, 68, 34), (255, 238, 136)


def _png(rgb) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb)).save(buf, format="PNG")
    return buf.getvalue()


def lantern() -> np.ndarray:
    """40×30 の小物（1 ドット＝1 画素）。空（上）と地面（下 6 行）の前に、黒い線で囲んだ灯籠。中に空と同じ色の窓と明かり。"""
    rgb = np.zeros((30, 40, 3), np.uint8)
    rgb[:] = SKY
    rgb[24:] = GROUND
    rgb[6:27, 14:26] = LINE
    rgb[7:26, 15:25] = BODY
    rgb[10:14, 17:23] = SKY        # 窓（空と同じ色。外の空とはつながっていない）
    rgb[16:19, 18:22] = LIGHT
    return rgb


def convert(rgb, **kw) -> convert_mod.StillResult:
    return convert_still(rgb, StillSettings.from_mode("pc98", width=rgb.shape[1], **kw))


def number(res, color) -> int:
    return int(np.flatnonzero(np.all(res.palette == color, axis=1))[0])


def read_png(data: bytes):
    """PNG の番号・パレット・tRNS（Pillow で読む）。"""
    img = Image.open(io.BytesIO(data))
    assert img.mode == "P"
    pal = np.array(img.getpalette(), np.uint8).reshape(-1, 3)
    return np.array(img), pal, img.info.get("transparency")


# ---- 項目と値の読み方 ----

def test_clear_is_the_last_item():
    assert ITEMS[-1] == "clear" and ITEMS[-2] == "canvas"
    for mode, m in MODES.items():
        assert m["clear"] is None, mode
    g = spec()["guide"]["items"]["clear"]
    assert g["cli"].startswith("--clear")


def test_parse_clear():
    c = clear_mod.parse_clear({"points": ["0,0", [5, 40], "1，2"], "colors": [3, "4"], "corners": True})
    assert c == clear_mod.Clear(((0, 0), (5, 40), (1, 2)), (3, 4), True)
    assert c.to_json() == {"points": [[0, 0], [5, 40], [1, 2]], "colors": [3, 4], "corners": True}
    for none in (None, {}, {"points": [], "colors": [], "corners": False}):
        assert clear_mod.parse_clear(none) is None
    assert clear_mod.parse_point("-1,5") == (-1, 5)   # 絵の外は当てるときに警告して飛ばす
    for bad in ("1", "1,2,3", "a,b", "1.5,2", [1, True]):
        with pytest.raises(ValueError, match="X,Y"):
            clear_mod.parse_point(bad)
    for bad in (-1, 256, "x", 1.5):
        with pytest.raises(ValueError, match="0〜255"):
            clear_mod.parse_color(bad)
    with pytest.raises(ValueError, match="知らない値"):
        clear_mod.parse_clear({"point": [[0, 0]]})
    with pytest.raises(ValueError, match="true か false"):
        clear_mod.parse_clear({"corners": "yes"})


# ---- 使わないときは前と同じバイト列 ----

# 変更前の出力（PNG・JSON）の SHA-256（tests/test_still_crop.py と同じ合成画像・同じ値）
LEGACY = {
    "pc98": ("04f68c6c0b89550d7736417c2b43985ba1840dff5be3de4ccab7f0031dc245df",
             "a9bde83a121643cf02c25bd4f1125f82eb358998f48fa120b02d212e66f6fd5b"),
    "modern": ("55e00597fff70bacea401f8cb70bee0ef3bcc3332094d4e2bdc804b1d566b889",
               "c749b8d148a2ea8fc25b1659248c6434c0e765f5b996948b371665222d8828e1"),
    "photo": ("7711e1fc0f4df801cf444d5fc6d5c6ac6d15ae96f3437bc97178c57897d20811",
              "be519a0f7c1ae282adbe2d0fe7735fdbcf2508413cedc6c8cb1a3f03b6ef479e"),
}


@pytest.fixture(scope="module")
def scene_png():
    return _png(enlarge_scene(make_scene(48, 30))[..., :3])


@pytest.mark.parametrize("mode", list(LEGACY))
def test_default_output_is_unchanged(scene_png, mode):
    for values in ({"mode": mode}, {"mode": mode, "clear": None}, {"mode": mode, "clear": {}},
                   {"mode": mode, "clear": {"points": [], "colors": [], "corners": False}}):
        out = convert_still_bytes(scene_png, "scene.png", values)
        assert (hashlib.sha256(out["png"]).hexdigest(), hashlib.sha256(out["json"].encode("utf-8")).hexdigest()) \
            == LEGACY[mode]
        assert "clear" not in out["info"] and "clear" not in out["info"]["settings"]
        assert b"tRNS" not in out["png"]
        web = json.loads(still_for_web(scene_png, "scene.png", json.dumps(values)))
        assert base64.b64decode(web["png_base64"]) == out["png"] and web["json_text"] == out["json"]


# ---- 選び方 ----

def test_connected_area_like_a_paint_fill():
    base = convert(lantern())
    sky = number(base, SKY)
    res = convert(lantern(), clear={"points": [[0, 0]]})
    t = res.transparent
    assert t == len(res.palette) == len(base.palette)
    # 外の空だけが透明（窓は空と同じ色でも、つながっていないので残る）
    want = np.zeros((30, 40), bool)
    want[:24] = True
    want[6:27, 14:26] = False
    assert np.array_equal(res.index == t, want)
    assert np.all(res.index[10:14, 17:23] == sky)
    # 透明にしなかったドットの番号は変わらない・パレットも同じ（番号がそろう）
    assert np.array_equal(res.index[~want], base.index[~want]) and np.array_equal(res.palette, base.palette)
    assert res.cleared.count == int(want.sum())
    # 窓を指すと窓だけ
    win = convert(lantern(), clear={"points": [[18, 11]]})
    assert np.count_nonzero(win.index == win.transparent) == 24


def test_whole_color():
    base = convert(lantern())
    sky = number(base, SKY)
    res = convert(lantern(), clear={"colors": [sky]})
    assert np.array_equal(res.index == res.transparent, base.index == sky)   # 外の空も窓も
    # 使われなくなった色もパレットに残す（数は 0）
    assert np.array_equal(res.palette, base.palette) and res.counts[sky] == 0
    info = convert_mod.result_info(res)
    assert info["palette"][sky]["count"] == 0 and info["colors"]["used"] == len(base.palette)
    assert info["clear"]["colors"] == [{"index": sky, "cleared": int((base.index == sky).sum()), "hex": "#CCDDFF"}]


def test_corners():
    base = convert(lantern())
    res = convert(lantern(), clear={"corners": True})
    t = res.transparent
    # 上の 2 つの角は空、下の 2 つの角は地面。どちらも透明、灯籠と窓は残る
    want = np.zeros((30, 40), bool)
    want[:] = True
    want[6:27, 14:26] = False
    assert np.array_equal(res.index == t, want)
    assert res.cleared.corners == int(want.sum())
    # 四隅が同じ塊なら 1 回分（警告もしない）
    rgb = lantern()
    rgb[24:] = SKY
    one = convert(rgb, clear={"corners": True})
    assert one.cleared.corners == int(np.count_nonzero(one.index == one.transparent)) and not one.warnings
    # 四隅から ＝ 4 つの角を指したのと同じ
    pts = convert(lantern(), clear={"points": [[0, 0], [39, 29]]})
    assert np.array_equal(pts.index, res.index)
    assert np.array_equal(res.index[~want], base.index[~want])


def test_combined_and_order_independent_result():
    base = convert(lantern())
    light = number(base, LIGHT)
    res = convert(lantern(), clear={"corners": True, "points": [[18, 11]], "colors": [light]})
    kept = res.index != res.transparent
    assert np.count_nonzero(kept) == 12 * 21 - 24 - 12   # 灯籠から窓と明かりを抜いた分
    info = convert_mod.result_info(res)["clear"]
    assert info["index"] == len(res.palette) and info["cleared"] == 40 * 30 - np.count_nonzero(kept)
    assert info["corners"]["cleared"] + info["points"][0]["cleared"] + info["colors"][0]["cleared"] == info["cleared"]
    assert info["points"] == [{"at": [18, 11], "color": number(base, SKY), "cleared": 24}]


def test_skips_with_warnings():
    base = convert(lantern())
    sky, light = number(base, SKY), number(base, LIGHT)
    res = convert(lantern(), clear={"corners": True, "points": [[40, 0], [-1, 3], [1, 1]], "colors": [sky, 9, light, light]})
    w = res.warnings
    assert "透明にする位置 40,0 は絵（40×30 ドット。0,0〜39,29）の外なので飛ばしました" in w
    assert any("-1,3" in x and "外" in x for x in w)
    assert "透明にする位置 1,1 はすでに透明なので飛ばしました" in w
    assert any("9 番はパレットにありません" in x for x in w)
    assert "透明にする色 {} 番はすでに透明なので飛ばしました".format(light) in w   # 2 回目
    info = convert_mod.result_info(res)["clear"]
    assert [p.get("skipped") for p in info["points"]] == ["outside", "outside", "already"]
    # 空の色は窓の分だけ透明に（外の空は四隅からで透明になっている）
    assert info["colors"][0] == {"index": sky, "cleared": 24, "hex": "#CCDDFF"}
    # 使われていない番号
    rgb = lantern()
    pal = np.array([[0, 0, 0], [255, 255, 255]] + [list(c) for c in (SKY, GROUND, LINE, BODY, LIGHT)], np.uint8)
    fixed = convert_still(rgb, StillSettings.from_mode("pc98", width=40, palette=pal, clear={"colors": [1]}))
    assert "透明にする色 1 番は絵の中で使われていないので飛ばしました" in fixed.warnings
    assert "透明にしたドットはありません（PNG には透明の番号だけを足しました）" in fixed.warnings


def test_stops_when_everything_is_transparent():
    with pytest.raises(StillError) as e:
        convert(lantern(), clear={"corners": True, "colors": list(range(5))})
    assert e.value.kind == "clear" and "全部のドット（40×30）が透明になる" in str(e.value)
    flat = np.zeros((10, 12, 3), np.uint8) + 120
    with pytest.raises(StillError, match="全部のドット"):
        convert(flat, clear={"points": [[3, 3]]})


def test_stops_when_the_palette_is_full():
    """読み込んだパレットが 256 色のとき（使わない色も残すので、パレットは 256 色のまま）。"""
    rgb = lantern()
    pal = np.array([[i, (i * 7) % 256, 255 - i] for i in range(256)], np.uint8)
    res = convert_still(rgb, StillSettings.from_mode("pc98", width=40, palette=pal))
    assert len(res.palette) == 256
    with pytest.raises(StillError) as e:
        convert_still(rgb, StillSettings.from_mode("pc98", width=40, palette=pal, clear={"points": [[0, 0]]}))
    assert e.value.kind == "clear" and "256 色でいっぱい" in str(e.value) and "255 色以下" in str(e.value)
    with pytest.raises(clear_mod.ClearError):
        clear_mod.clear_dots(np.zeros((2, 2), np.uint8), 256, clear_mod.Clear(corners=True))


def test_canvas_corners_are_the_margin():
    """余白を足したときは、四隅は余白（いちばん暗い色）。座標は余白も含めた出力のドットの位置。"""
    res = convert(lantern(), canvas=(48, 34), clear={"corners": True})
    assert res.index.shape == (34, 48)
    t = res.transparent
    assert np.all(res.index[:2] == t) and np.all(res.index[:, :4] == t)   # 余白は全部透明
    assert np.all(res.index[2:32, 4:44] != t)   # 絵には暗い色がつながっていない（線は余白に触れない）


# ---- PNG・JSON の形 ----

def test_png_keeps_numbers_and_adds_one_transparent_entry():
    rgb = lantern()
    base = convert_still_bytes(_png(rgb), "l.png", {"width": 40})
    out = convert_still_bytes(_png(rgb), "l.png", {"width": 40, "clear": {"corners": True}})
    idx0, pal0, t0 = read_png(base["png"])
    idx1, pal1, t1 = read_png(out["png"])
    k = len(base["result"].palette)
    assert t0 is None and t1 == k
    assert np.array_equal(pal1[:k], pal0[:k]) and pal1[k].tolist() == [0, 0, 0]
    keep = idx1 != k
    assert np.array_equal(idx1[keep], idx0[keep])
    rgba = np.array(Image.open(io.BytesIO(out["png"])).convert("RGBA"))
    assert np.array_equal(rgba[..., 3] == 0, ~keep) and np.all(rgba[keep][:, 3] == 255)
    # tRNS は PLTE と IDAT の間。長さは色の数＋1（透明の番号だけ 0）
    data = out["png"]
    p = data.index(b"tRNS")
    n = int.from_bytes(data[p - 4:p], "big")
    assert n == k + 1 and data[p + 4:p + 4 + n] == b"\xff" * k + b"\x00"
    assert data.index(b"PLTE") < p < data.index(b"IDAT")
    # 16 色＋透明 = 17 番まで → 8 ビット。15 色＋透明なら 4 ビットのまま
    assert out["result"].transparent == k


def test_json_records_clear_only_when_used():
    out = convert_still_bytes(_png(lantern()), "l.png", {"width": 40, "clear": {"corners": True, "points": [[18, 11]]}})
    info = out["info"]
    assert info["settings"]["clear"] == {"points": [[18, 11]], "colors": [], "corners": True}
    pre = info["preset"]
    assert list(pre["changed"]) == ["find_grid", "width", "clear"]
    assert pre["changed"]["clear"]["preset"] is None
    assert list(pre["values"])[-1] == "clear" and pre["values"]["clear"] == info["settings"]["clear"]
    keys = list(info)
    assert keys.index("palette") < keys.index("clear") < keys.index("settings")
    assert info["clear"]["index"] == len(info["palette"])


def test_save_palette_has_only_colors(tmp_path):
    src = tmp_path / "l.png"
    src.write_bytes(_png(lantern()))
    gpl = tmp_path / "l.gpl"
    assert cli.main([str(src), "--width", "40", "--clear-corners", "--out", str(tmp_path / "o"), "-q",
                     "--save-palette", str(gpl)]) == 0
    info = json.loads((tmp_path / "o.json").read_text(encoding="utf-8"))
    rows = [ln for ln in gpl.read_text(encoding="utf-8").splitlines() if ln[:1].isdigit() or ln[:1] == " "]
    assert len(rows) == len(info["palette"]) == info["clear"]["index"]


# ---- CLI とブラウザ版 ----

def test_cli_matches_the_web(tmp_path, capsys):
    data = _png(lantern())
    src = tmp_path / "l.png"
    src.write_bytes(data)
    base = convert(lantern())
    light = number(base, LIGHT)
    args = ["--width", "40", "--clear-corners", "--clear", "18,11", "--clear", "99,0", "--clear-color", str(light)]
    assert cli.main([str(src), "--out", str(tmp_path / "o"), *args]) == 0
    cap = capsys.readouterr()
    assert "透明にしたドット" in cap.out and "四隅から・つながった所 2 か所・その色を全部 1 色" in cap.out
    assert "99,0 は絵" in cap.err
    values = {"width": 40, "clear": {"corners": True, "points": [[18, 11], [99, 0]], "colors": [light]}}
    web = json.loads(still_for_web(data, "l.png", json.dumps(values)))
    assert web["ok"], web
    assert base64.b64decode(web["png_base64"]) == (tmp_path / "o.png").read_bytes()
    assert web["json_text"] == (tmp_path / "o.json").read_text(encoding="utf-8")
    assert web["clear"] == json.loads(web["json_text"])["clear"]
    # 画面は透明にする前までの結果を取っておき、透明にする所だけを変えたときに使い回す（結果は同じバイト列）
    again = json.loads(still_for_web(data, "l.png", json.dumps({"width": 40, "clear": {"points": [[0, 0]]}})))
    fresh = convert_still_bytes(data, "l.png", {"width": 40, "clear": {"points": [[0, 0]]}})
    assert base64.b64decode(again["png_base64"]) == fresh["png"] and again["json_text"] == fresh["json"]
    # その色を全部: クリックしたドットの番号（透明にする前の絵から）
    assert json.loads(clear_pick_for_web(18, 17)) == {"ok": True, "index": light, "hex": "#FFEE88"}
    assert not json.loads(clear_pick_for_web(40, 0))["ok"]
    # 別の設定・別の画像では取っておいた結果を使わない
    other = json.loads(still_for_web(data, "l.png", json.dumps({"width": 20, "clear": {"corners": True}})))
    assert base64.b64decode(other["png_base64"]) == convert_still_bytes(data, "l.png", {"width": 20, "clear": {"corners": True}})["png"]


def test_cli_and_web_errors(tmp_path, capsys):
    src = tmp_path / "l.png"
    src.write_bytes(_png(lantern()))
    for bad, word in (("--clear", "1"), ("--clear-color", "300")):
        with pytest.raises(SystemExit):
            cli.main([str(src), "--width", "40", bad, word])
        err = capsys.readouterr().err
        assert ("0〜255" if bad == "--clear-color" else "X,Y") in err
    assert cli.main([str(src), "--width", "40", "--out", str(tmp_path / "o"), "--clear-color", "0", "--clear-color", "1",
                     "--clear-color", "2", "--clear-color", "3", "--clear-color", "4"]) == 1
    assert "全部のドット" in capsys.readouterr().err
    web = json.loads(still_for_web(src.read_bytes(), "l.png", json.dumps({"width": 40, "clear": {"colors": [0, 1, 2, 3, 4]}})))
    assert not web["ok"] and web["kind"] == "clear"


# ---- 色を入れ替えて動かす（#36）に渡せる ----

def test_cleared_png_goes_to_animate():
    base = convert(lantern())
    light, body = number(base, LIGHT), number(base, BODY)
    out = convert_still_bytes(_png(lantern()), "l.png", {"width": 40, "clear": {"corners": True}})
    pic = am.read_picture(out["png"])
    t = out["result"].transparent
    assert pic.indexed and pic.palette[t].tolist() == [0, 0, 0, 0]
    res = am.animate_bytes(out["png"], "l.png", {"effects": [{"mode": "blink", "colors": [light, body], "lengths": [2, 1]}]})
    gif = Image.open(io.BytesIO(res["gif"]))
    assert gif.n_frames == 2 and "transparency" in gif.info
    clear = out["result"].index == t
    for i in range(gif.n_frames):
        gif.seek(i)
        rgba = np.array(gif.convert("RGBA"))
        assert np.array_equal(rgba[..., 3] == 0, clear)


# ---- つながりの探し方・32 ビット ----

def test_label_regions_matches_label_blobs():
    rng = np.random.default_rng(3)
    idx = (rng.integers(0, 3, (40, 50)) // 2).astype(np.uint8)
    a = label_regions(idx, np.ones(idx.shape, bool))
    b = am.label_blobs(idx, np.ones(idx.shape, bool))
    pairs = {(int(x), int(y)) for x, y in zip(a.ravel(), b.ravel())}
    assert len(pairs) == len(np.unique(a)) == len(np.unique(b))


@pytest.mark.skipif(not AVAILABLE, reason="intp と int64 を区別できない環境（Windows など）")
def test_runs_with_32bit_intp():
    s = dict(canvas=(48, 34), clear={"corners": True, "points": [[18, 11]], "colors": [2]})
    want = convert(lantern(), **s)
    with emulate_int32():
        got = convert(lantern(), **s)
    assert np.array_equal(want.index, got.index) and np.array_equal(want.counts, got.counts)
