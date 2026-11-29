"""素材ごとに別の PNG で保存する（`items.py`、CLI の --items、画面の「素材ごとに別の PNG で保存」）。

- 切り分けたコマごとに透明な余白を切り詰めた <出力名>_item01.png… と、一覧 <出力名>_items.json を書く（番号は切り分けの順）
- 今までのシートなどはそのまま（--items を付けないときの出力はバイト単位で同じ。付けても今までのファイルは同じ）
- 手の直しは入り、キャンバスを倍数にそろえるは素材ごとに効く。順番・r・上げ下げ・そろえ方・左右反転は使わない
- つなげるときは全部のファイルで通しの番号。動きをまとめる（--anims）では使えない
- 画面と CLI の出力はバイト単位で同じ
"""

from __future__ import annotations

import base64
import dataclasses
import json

import numpy as np
import pytest

from retrocore.sprite import SpriteSettings
from retrocore.sprite import convert as C
from retrocore.sprite import frames as F
from retrocore.sprite import items as I
from retrocore.sprite import join as J
from retrocore.sprite.image import save_rgba
from test_sprite_frames import make_strip
from test_sprite_rows import make_rows


@pytest.fixture(scope="module")
def sheet():
    return make_rows(2, 2)   # 2 段 × 2 列（家具を 2×2 に並べた絵の代わり）


@pytest.fixture(scope="module")
def result(sheet):
    return F.convert_frames(sheet, SpriteSettings(), F.FrameSettings())


def _crop(a):
    ys = np.flatnonzero((a[..., 3] > 0).any(1))
    xs = np.flatnonzero((a[..., 3] > 0).any(0))
    return a[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]


def test_items_are_cropped_frames_in_cut_order(result):
    items, warnings = I.make_items(result, "props")
    assert not warnings
    assert [it.name for it in items] == ["item01", "item02", "item03", "item04"]
    assert [it.file_name for it in items] == [f"props_item0{k}.png" for k in range(1, 5)]
    for k, it in enumerate(items):
        assert np.array_equal(it.rgba, _crop(result.frames[k]))
        h, w = it.rgba.shape[:2]
        # 切り詰めたので、上下左右の端に描かれた所がある
        assert (it.rgba[0, :, 3] > 0).any() and (it.rgba[-1, :, 3] > 0).any()
        assert (it.rgba[:, 0, 3] > 0).any() and (it.rgba[:, -1, 3] > 0).any()
        b = result.boxes[k]
        assert it.info == {"name": it.name, "image": it.file_name, "width": w, "height": h,
                           "pivot": {"x": w / 2, "y": h}, "ground_y": h,
                           "source": {"frame": k + 1, "x": b.x0, "y": b.y0, "width": b.x1 - b.x0, "height": b.y1 - b.y0}}
    # 段に分けた順（上の段の左、右、下の段の左、右）
    assert [result.boxes[k].row for k in range(4)] == [0, 0, 1, 1]
    info = json.loads(I.items_json(items, result))
    assert info["kind"] == "sprite_items" and info["count"] == 4 and len(info["items"]) == 4
    assert info["dot_size"]["x"] == round(float(result.dot_size[0]), 3)


def test_canvas_multiple_per_item(result):
    items, _ = I.make_items(result, "props", 16, "bottom")
    plain, _ = I.make_items(result, "props")
    for it, p in zip(items, plain):
        h, w = it.rgba.shape[:2]
        ph, pw = p.rgba.shape[:2]
        assert w % 16 == 0 and h % 16 == 0 and w - pw < 16 and h - ph < 16
        rec = it.info["canvas"]
        assert rec["width"] == pw and rec["height"] == ph and rec["bottom"] == 0
        assert np.array_equal(it.rgba[rec["top"]:rec["top"] + ph, rec["left"]:rec["left"] + pw], p.rgba)
        assert it.info["pivot"] == {"x": pw / 2 + rec["left"], "y": ph + rec["top"]}
        assert it.info["ground_y"] == h   # 下ぞろえ: 足元は絵の下端のまま
    centered, _ = I.make_items(result, "props", 16, "center")
    assert all(c.info["canvas"]["align"] == "center" for c in centered)


def test_order_flip_and_shift_are_not_used(sheet, result):
    """再生の順番・r・コマごとの上げ下げ・そろえ方は素材に関係しない（切り詰めると同じ絵）。"""
    other = F.convert_frames(sheet, SpriteSettings(), F.FrameSettings(align="center", align_y="keep", shift_y=(0, -3, 2, 0)))
    a, _ = I.make_items(result, "p")
    b, _ = I.make_items(other, "p")
    assert all(np.array_equal(x.rgba, y.rgba) for x, y in zip(a, b))


def test_edits_are_included_and_empty_frame_is_skipped(result):
    frames = [f.copy() for f in result.frames]
    ys, xs = np.nonzero(frames[0][..., 3] > 0)
    y, x = int(ys[0]), int(xs[0])
    frames[0][y, x, :3] = frames[0][int(ys[-1]), int(xs[-1]), :3]   # 直したドット（パレットの別の色）
    frames[2][...] = 0                                             # 全部消したコマ
    edited = dataclasses.replace(result, frames=frames)
    items, warnings = I.make_items(edited, "p")
    assert [it.name for it in items] == ["item01", "item02", "item04"]   # 番号は切り分けの順のまま
    assert np.array_equal(items[0].rgba, _crop(frames[0]))
    assert len(warnings) == 1 and "3 コマ目" in warnings[0] and "item03" in warnings[0]


def test_join_numbers_through_all_files(sheet):
    res = J.convert_frame_files([("props.png", sheet), ("more.png", make_strip(2, seed=5))], SpriteSettings(),
                                F.FrameSettings())
    items, _ = I.make_items(res, "props")
    assert [it.name for it in items] == [f"item0{k}" for k in range(1, 7)]
    assert [(it.info["source"]["file"], it.info["source"]["file_frame"]) for it in items] == \
        [("props.png", 1), ("props.png", 2), ("props.png", 3), ("props.png", 4), ("more.png", 1), ("more.png", 2)]
    assert I.item_label(7, 120) == "item007"


def _run_cli(tmp_path, sheet, sub, extra):
    from apps.sprite.cli import main
    src = tmp_path / "props.png"
    save_rgba(sheet, src)
    out = tmp_path / sub / "props_sprite.png"
    assert main([str(src), "-o", str(out), "-q", "--frames"] + extra) == 0
    return {p.name: p.read_bytes() for p in out.parent.iterdir()}


def test_without_items_output_is_unchanged(tmp_path, sheet):
    """印なし: 今までと同じファイル。印あり: 今までのファイルはバイト単位で同じで、素材と一覧が増えるだけ。"""
    for extra in ([], ["--canvas-multiple", "16", "--mirror"]):
        before = _run_cli(tmp_path, sheet, "a" + str(len(extra)), extra)
        after = _run_cli(tmp_path, sheet, "b" + str(len(extra)), extra + ["--items"])
        assert not any("_item" in k for k in before)
        added = sorted(set(after) - set(before))
        assert added == ["props_sprite_item01.png", "props_sprite_item02.png", "props_sprite_item03.png",
                         "props_sprite_item04.png", "props_sprite_items.json"]
        for k in before:
            assert after[k] == before[k], k


@pytest.mark.parametrize("canvas", [None, {"multiple": 16, "align": "bottom"}, {"multiple": 8, "align": "center"}])
def test_cli_and_web_bytes_match(tmp_path, sheet, canvas):
    extra = ["--items"]
    if canvas:
        extra += ["--canvas-multiple", str(canvas["multiple"]), "--canvas-align", canvas["align"]]
    cli = _run_cli(tmp_path, sheet, "cli", extra)
    conv = json.loads(C.frames_convert_for_web(C.encode_png(sheet), json.dumps({"frames": {}})))
    assert conv["ok"] and conv["made"], conv
    req = {"token": conv["token"], "base": "props_sprite"}
    if canvas:
        req["canvas"] = canvas
    got = json.loads(C.frames_items_for_web(json.dumps(req)))
    assert got["ok"], got
    web = {it["file_name"]: base64.b64decode(it["png_base64"]) for it in got["items"]}
    web[got["json_name"]] = got["json"].encode("utf-8")
    assert len(web) == 5
    for k, v in web.items():
        assert cli[k] == v, k
    assert [it["name"] for it in got["items"]] == ["item01", "item02", "item03", "item04"]


def test_web_items_use_edits(sheet):
    """画面: 「ドットを直す」の直しを当てた結果から作る（CLI の --edits と同じ）。"""
    from retrocore.sprite import touchup as T
    conv = json.loads(C.frames_convert_for_web(C.encode_png(sheet), json.dumps({"frames": {}})))
    before = json.loads(C.frames_items_for_web(json.dumps({"token": conv["token"], "base": "p"})))
    w, h = conv["frame_width"], conv["frame_height"]
    res = C._FRAMES_CACHE["result"]
    ys, xs = np.nonzero(res.frames[0][..., 3] > 0)
    t = T.Touchup(frames={1: [T.Dot(int(xs[0]), int(ys[0]), None)]}, frame_width=w, frame_height=h,
                  frame_count=conv["frame_count"])
    ed = json.loads(C.frames_edits_for_web(json.dumps({"token": conv["token"],
                                                       "edits": json.loads(T.touchup_json(t, T.palette_of(res.frames)))})))
    assert ed["ok"] and ed["applied"], ed
    after = json.loads(C.frames_items_for_web(json.dumps({"token": conv["token"], "base": "p"})))
    assert after["items"][0]["png_base64"] != before["items"][0]["png_base64"]
    assert after["items"][1]["png_base64"] == before["items"][1]["png_base64"]


def test_web_items_errors():
    got = json.loads(C.frames_items_for_web(json.dumps({"token": -5, "base": "p"})))
    assert not got["ok"] and "変換の結果がありません" in got["error"]
    got = json.loads(C.frames_items_for_web(json.dumps({"token": 1, "nope": 1})))
    assert not got["ok"] and "nope" in got["error"]


def test_cli_rejects_items_without_frames_and_with_anims(tmp_path, sheet, capsys):
    from apps.sprite.cli import main
    src = tmp_path / "props.png"
    save_rgba(sheet, src)
    with pytest.raises(SystemExit):
        main([str(src), "-o", str(tmp_path / "o.png"), "-q", "--items"])
    assert "--frames と一緒に" in capsys.readouterr().err
    cfg = tmp_path / "a.anims.json"
    cfg.write_text(json.dumps({"anims": [{"name": "idle", "files": ["props.png"]}]}), encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["--anims", str(cfg), "-o", str(tmp_path / "o.png"), "-q", "--items"])
    assert "--items は --anims では使えません" in capsys.readouterr().err


def test_compare_uses_items(tmp_path, result):
    """「大きさをくらべる」: 素材の PNG をそのまま渡すと、切り詰めた絵どうしが並ぶ（名前は item01…）。"""
    from retrocore.sprite import compare as K
    items, _ = I.make_items(result, "p", 16)
    res = K.compare_entries([(f"{it.name}.png", C.encode_png(it.rgba), None) for it in items])
    assert [it["label"] for it in res["items"]] == ["item01", "item02", "item03", "item04"]
    plain, _ = I.make_items(result, "p")
    res2 = K.compare_entries([(f"{it.name}.png", C.encode_png(it.rgba), None) for it in plain])
    assert res["png"] == res2["png"]   # 倍数にそろえても、くらべる画像は同じ（余白は切り詰める）


def test_items_run_with_int32_numpy(result):
    from int32_numpy import AVAILABLE, emulate_int32
    if not AVAILABLE:
        pytest.skip("intp と int64 を区別できない環境（Windows など）")
    want, _ = I.make_items(result, "p", 16)
    with emulate_int32():
        got, _ = I.make_items(result, "p", 16)
    assert all(np.array_equal(a.rgba, b.rgba) and a.info == b.info for a, b in zip(want, got))
